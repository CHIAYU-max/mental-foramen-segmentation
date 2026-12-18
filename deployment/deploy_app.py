"""2026-12-11 部署流程的執行版本(使用者要求「1、2 做不同版本看看」;EXPERIMENTS.md「2026-12-11 部署版本: 常駐、編譯快取、不用 torch」)。

流程邏輯完全沿用 deploy_pipeline.py(stage1 / side_rows / cascade 與命令列預設: ov_mixed、快速輪廓、瘦身解碼器 INT8 種子 0、
串接聯集、牙距旗標 1.8、邊界距離轉介、KMP_BLOCKTIME=0),這裡只換「怎麼啟動」與「模型怎麼跑」:
  --backend ultralytics  現行: ultralytics + torch 跑兩個 YOLO(fast_masks),U-Net 後處理用 torch
  --backend notorch      不載入 torch / ultralytics(torch_stub 替身,執行時用到就報錯): YOLO 用 ov_yolo.OVSegModel,
                         U-Net 放大用 cv2.resize(--upsample exact = 與 torch 逐位元相同的 NumPy 版,較慢)
  --ov-cache DIR         OpenVINO 編譯快取(第二次啟動起省下編譯時間)
  --cv2-threads N        OpenCV 執行緒數;預設 1(現行版 import ultralytics 時被設成單執行緒,兩版一致)
  --teeth-device D       notorch: 牙齒模型(第一階段 FP32)放在 GPU.0(Iris Xe)或 GPU.1(4050),--teeth-precision f32 / f16
  --threads N            notorch: 每個 OpenVINO 模型最多用 N 個執行緒(0 = 全部)
  --workers K            run: 開 K 個 process 各處理一部分影像(notorch,每個 --threads 預設 12 / K),量多核平行的吞吐量;
                         2026-12-17 起也支援 --backend cuda(K 個 process 共用同一張 GPU,避開 GIL);所有 worker 載入完才一起開始計時
  --backend cuda         GPU 版(RTX 4050): 同 deploy_pipeline --device cuda --precision fp16(兩個 YOLO PyTorch FP32、U-Net FP16)
  --gpu-batch            cuda: 串接式同一折的左右兩側 ROI 合成 batch 一起推論(先跑第 0、1 折,有分歧的 ROI 再一起跑第 2–4 折)
  --pipeline             run: 多張影像時,下一張的讀圖 + 第一階段和這一張的第二階段同時做(另一個執行緒);每張結果不變
用法:
  python deploy_app.py run <影像或資料夾…> [--out DIR]          一次處理完就結束(每次啟動都要載入)
  python deploy_app.py watch <資料夾> [--out DIR] [--warmup IMG]  常駐: 模型只載入一次,資料夾出現新影像就處理,結果寫 <名稱>.json
每張的結果: {"pano", "sides": {象限: deploy_pipeline.side_rows 的一列}, "ms": {各段}, "total_ms"};另外印一行 STARTUP / IMAGE 計時給量測腳本讀。
"""
import time

T0 = time.perf_counter()
import argparse
import json
import os
import sys
from pathlib import Path

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "watch"])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--backend", choices=["ultralytics", "notorch", "cuda"], default="ultralytics",
                    help="cuda = GPU 版(同 deploy_pipeline --device cuda --precision fp16: 兩個 YOLO PyTorch FP32、U-Net FP16)")
    ap.add_argument("--yolo-half", action="store_true", help="cuda: 兩個 YOLO 改 PyTorch FP16")
    ap.add_argument("--yolo-engine", help="cuda: 兩個 YOLO 改用這個資料夾的 TensorRT engine(teeth.engine、t32.engine)")
    ap.add_argument("--gpu-batch", action="store_true", help="cuda: 同一折的左右兩側 ROI 合成一個 batch 推論")
    ap.add_argument("--ov-cache")
    ap.add_argument("--upsample", choices=["cv2", "exact"], default="cv2", help="notorch 的 U-Net 放大")
    ap.add_argument("--cv2-threads", type=int, default=1)
    ap.add_argument("--share-input", action="store_true", help="同一個 ROI 縮放到 512 的結果各折共用(輸出相同)")
    ap.add_argument("--torch-threads", type=int, default=0, help="ultralytics 版: torch.set_num_threads(0 = 預設)")
    ap.add_argument("--teeth-device", default="CPU", help="notorch: 牙齒模型的 OpenVINO 裝置(CPU / GPU.0 / GPU.1)")
    ap.add_argument("--teeth-precision", choices=["f32", "f16"], default="f32")
    ap.add_argument("--pipeline", action="store_true", help="run: 第一階段與第二階段重疊執行")
    ap.add_argument("--stage1-cores", choices=["ANY_CORE", "PCORE_ONLY", "ECORE_ONLY"], help="notorch: 兩個 YOLO 的核心類型(SCHEDULING_CORE_TYPE)")
    ap.add_argument("--unet-cores", choices=["ANY_CORE", "PCORE_ONLY", "ECORE_ONLY"], help="U-Net 的核心類型")
    ap.add_argument("--threads", type=int, default=0, help="notorch: 每個 OpenVINO 模型的執行緒數(0 = 全部)")
    ap.add_argument("--workers", type=int, default=0, help="run: 分成 K 個 process 平行處理(notorch 或 cuda)")
    ap.add_argument("--barrier", help=argparse.SUPPRESS)  # run_workers 內部用: 載入完寫 ready_<id>,等 go 出現才開始
    ap.add_argument("--worker-id", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--util", help="記錄每秒各核心 CPU 與 NVIDIA GPU 使用率到這個 CSV")
    ap.add_argument("--out", help="結果 JSON 的資料夾(預設不寫檔,只印)")
    ap.add_argument("--warmup", help="watch: 載入後先跑這張影像一次(觸發第一次推論的編譯)")
    ap.add_argument("--poll", type=float, default=0.2, help="watch: 檢查資料夾的間隔秒數")
    ap.add_argument("--max-images", type=int, default=0, help="watch: 處理這麼多張就結束(量測用;0 = 不限)")
    return ap.parse_args()


class App:
    def __init__(self, backend="ultralytics", ov_cache=None, upsample="cv2", cv2_threads=1, share_input=False, torch_threads=0,
                 teeth_device="CPU", teeth_precision="f32", threads=0, stage1_cores=None, unet_cores=None, gpu_batch=False,
                 yolo_half=False, yolo_engine=None):
        self.backend, self.upsample, self.gpu_batch = backend, upsample, gpu_batch
        t = {}
        a = time.perf_counter()
        if backend == "notorch":
            import deployment.torch_stub as torch_stub
            torch_stub.install()
        if ov_cache:
            import openvino as ov
            base, cache = ov.Core, str(ov_cache)

            class CachedCore(base):  # ultralytics、deploy_pipeline、ov_yolo 都用 ov.Core(): 每個都設同一個快取資料夾
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.set_property({"CACHE_DIR": cache})
            ov.Core = CachedCore
        os.environ.setdefault("TIMING_ENV_LOG", "0")
        import deployment.deploy_pipeline as dp
        import cv2
        import numpy as np
        t["import"] = (time.perf_counter() - a) * 1e3
        self.dp, self.cv2, self.np = dp, cv2, np
        # 與 deploy_pipeline 命令列預設相同
        dp.DEVICE, dp.FAST_ARGMAX, dp.RULE, dp.MARGIN_REFER = "cpu", True, "center", 0.138
        dp.GAP_FLAG, dp.UNET_WEIGHTS, dp.TEETH_IMGSZ, dp.T32_IMGSZ, dp.CASCADE_OUT = dp.DEPLOY_GAP_FLAG, dp.DEPLOY_UNET_TAG, 1024, 640, "union"
        import stage1.fdi_cropped as fdi_cropped
        fdi_cropped.FAST_JAWS = True  # 2026-12-16 deploy_pipeline 預設(候選牙 mask 只存框內、上下顎一維精確解;954 張逐項相同)
        a = time.perf_counter()
        if backend == "cuda":
            import deployment.fast_masks as fast_masks
            import torch
            fast_masks.install(contours=True)
            dp.DEVICE = "cuda"
            dp.UNET_GRAPH = True  # 2026-12-16 deploy_pipeline --device cuda 預設(U-Net CUDA Graph,輸出逐位元相同)
            dp.YOLO_HALF, dp.YOLO_ENGINE = yolo_half, yolo_engine
            self.teeth, self.model32 = dp.load_yolo("pt")  # deploy_pipeline --device cuda 會把 --yolo 改成 pt
            self.ctx = torch.inference_mode
        elif backend == "ultralytics":
            import deployment.fast_masks as fast_masks
            import torch
            fast_masks.install(contours=True)
            self.teeth, self.model32 = dp.load_yolo("ov_mixed")  # ultralytics 第一次推論時才真的載入 / 編譯
            self.ctx = torch.inference_mode
            if torch_threads:
                torch.set_num_threads(torch_threads)
        else:
            import contextlib
            import deployment.ov_yolo as ov_yolo
            self.teeth = ov_yolo.OVSegModel(dp.TEETH_MODEL.parent / f"{dp.TEETH_MODEL.stem}_openvino_model", 1024,
                                            device=teeth_device, precision=teeth_precision, threads=threads, core_type=stage1_cores)
            self.model32 = dp.Imgsz(ov_yolo.OVSegModel(dp.YOLO_INT8 / "teeth32_int8_openvino_model", 640, threads=threads,
                                                       core_type=stage1_cores), 640)
            self.ctx = contextlib.nullcontext
            app = self

            def unet_call(unet, gray):
                # Int8UNet.__call__ 的 notorch 版: 同樣的縮放與 OpenVINO 推論,只換掉放大(torch → cv2 / NumPy)
                return app._classify(unet.compiled(dp.unet_input(gray, unet.size))[0], *gray.shape)
            dp.Int8UNet.__call__ = unet_call
        if share_input:
            # 串接式對同一個 ROI(同一個 gray 物件)呼叫多個折: 縮放結果算一次、各折共用(Int8UNet 用的是 dp.unet_input)
            orig, memo = dp.unet_input, {}

            def shared(gray, size):
                key = (id(gray), size)
                hit = memo.get(key)
                if hit is None or hit[0] is not gray:
                    memo.clear()
                    hit = memo[key] = (gray, orig(gray, size))
                return hit[1]
            dp.unet_input = shared
        t["load_yolo"] = (time.perf_counter() - a) * 1e3
        a = time.perf_counter()
        if unet_cores:
            import openvino as ov
            base_compile = ov.Core.compile_model

            def compile_cores(core, model, device="CPU", config=None):
                # Int8UNet 用 ov.Core().compile_model(xml, "CPU", config): 加上核心類型
                return base_compile(core, model, device, {**(config or {}), "SCHEDULING_CORE_TYPE": unet_cores})
            ov.Core.compile_model = compile_cores
        self.models = dp.load_stage2(0, threads, "fp16" if backend == "cuda" else "int8")
        if unet_cores:
            ov.Core.compile_model = base_compile
        t["load_unet"] = (time.perf_counter() - a) * 1e3
        cv2.setNumThreads(cv2_threads if cv2_threads > 1 else 0)  # 放在載入之後: ultralytics import 時會設成 0
        if backend == "notorch":
            import deployment.torch_stub as torch_stub
            torch_stub.arm()  # 之後只要碰到 torch / ultralytics 就報錯
            assert "torch" not in sys.modules or type(sys.modules["torch"]).__name__ == "StubModule"
        self.load_ms = t

    def _classify(self, y, h, w):
        # logits (1, 3, sh, sw) 放大回 ROI: cv2.resize,或逐位元同 torch F.interpolate 的 NumPy(較慢);快速取類別同 Int8UNet
        dp, cv2, np = self.dp, self.cv2, self.np
        if self.upsample == "exact":
            import deployment.ov_yolo as ov_yolo
            c, sh, sw = y.shape[1:]
            y0, y1, wy = ov_yolo.axis(0, h, sh, h)
            x0, x1, wx = ov_yolo.axis(0, w, sw, w)
            one = np.float32(1)
            hx = y[0][:, :, x0] * (one - wx) + y[0][:, :, x1] * wx
            l0, l1, l2 = hx[:, y0] * (one - wy)[None, :, None] + hx[:, y1] * wy[None, :, None]
        else:
            l0, l1, l2 = (cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR) for ch in y[0])
        return {dp.NAMES[0]: (l1 > l0) & (l1 >= l2), dp.NAMES[1]: (l2 > l0) & (l2 > l1)}

    def first(self, path):
        # 讀圖 + 第一階段(兩個 YOLO);--pipeline 時在另一個執行緒跑(只用 teeth / model32,不碰 U-Net)
        clock = self.dp.Clock()
        a = time.perf_counter()
        with self.ctx():
            img = clock("read", self.cv2.imread, str(path))
            if img is None:
                raise ValueError(f"讀不到影像 {path}")
            lower, rois, sides = self.dp.stage1(img, self.teeth, self.model32, clock)
        return path, a, clock, img, lower, rois, sides

    def second(self, path, a, clock, img, lower, rois, sides):
        with self.ctx():
            preds = self._cascade_batch(img, rois, clock) if self.gpu_batch and rois else None
            rows, _ = self.dp.side_rows(img, rois, sides, self.models, clock, preds)
        total = (time.perf_counter() - a) * 1e3
        return {"pano": Path(path).name, "teeth": len(lower), "sides": {str(q): r for q, r in rows.items()},
                "ms": {k: round(v, 2) for k, v in clock.t.items()}, "total_ms": round(total, 2)}

    def run(self, path):
        return self.second(*self.first(path))

    def _unet_batch(self, unet, grays):
        # TorchUNet.__call__ 的 batch 版: 每個 ROI 同樣縮放成 512 × 512,疊成一個 batch 推論,再各自放大回自己的 ROI 大小
        import torch
        dp, np = self.dp, self.np
        x = torch.from_numpy(np.ascontiguousarray(np.concatenate([dp.unet_input(g, unet.size) for g in grays]))).cuda()
        logits = unet.net(x.half() if unet.half else x).float()
        outs = []
        for i, g in enumerate(grays):
            up = torch.nn.functional.interpolate(logits[i:i + 1], size=g.shape, mode="bilinear", align_corners=False)
            l0, l1, l2 = up[0]
            outs.append({dp.NAMES[0]: (l1 > l0) & (l1 >= l2), dp.NAMES[1]: (l2 > l0) & (l2 > l1)})
        return [{k: v.cpu().numpy() for k, v in o.items()} for o in outs]

    def _cascade_batch(self, img, rois, clock):
        # deploy_pipeline.cascade(正式設定: 沒有 --first-tag、快速取類別)的左右合併版: 第 0、1 折兩側一起跑,
        #   不一致的 ROI 再一起跑第 2–4 折;合併規則(union / 多數決)與 lcc 完全照 cascade
        dp = self.dp
        assert dp.FIRST is None and dp.FAST_ARGMAX and dp.CASCADE_OUT in ("union", "intersection")
        grays = {s: dp.side_gray(img, box, clock) for s, box in rois.items()}
        sides = list(grays)
        preds = {s: [] for s in sides}
        for m in self.models[:2]:
            for s, o in zip(sides, clock("stage2_model", self._unet_batch, m, [grays[s] for s in sides])):
                preds[s].append(o)
        need = []
        for s in sides:
            a, b = preds[s][0]["mf"], preds[s][1]["mf"]
            if not (a.any() == b.any() and (not a.any() or dp.iou(a, b) >= dp.TAU)):
                need.append(s)
        if need:
            for m in self.models[2:]:
                for s, o in zip(need, clock("stage2_model", self._unet_batch, m, [grays[s] for s in need])):
                    preds[s].append(o)
        out = {}
        for s in sides:
            ps = preds[s]
            merge = (lambda ps: {c: ps[0][c] | ps[1][c] for c in ps[0]}) if dp.CASCADE_OUT == "union" and len(ps) == 2 else dp.vote
            out[s] = (clock("stage2_post", lambda: (lambda v: {**v, "mf": dp.largest(v["mf"])})(merge(ps))), len(ps))
        return out

    def run_many(self, paths, pipeline=False):
        if not pipeline:
            for p in paths:
                yield self.run(p)
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as ex:
            nxt = ex.submit(self.first, paths[0]) if paths else None
            for i in range(len(paths)):
                cur = nxt.result()
                nxt = ex.submit(self.first, paths[i + 1]) if i + 1 < len(paths) else None
                yield self.second(*cur)


def run_workers(args):
    # K 個 process 各處理 1 / K 的影像(交錯分配);吞吐量 = 全部張數 ÷ 最慢那個 process 的處理時間(不含各自的啟動)。
    # 2026-12-17: 加 --backend cuda;所有 worker 載入完(寫 ready_<i>)才一起開始(go),避免各自啟動時間不同讓區間錯開、高估吞吐量。
    import subprocess
    import tempfile
    paths = []
    for s in args.inputs:
        p = Path(s)
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    k = args.workers
    if args.backend not in ("notorch", "cuda"):
        raise SystemExit("--workers 只支援 --backend notorch / cuda")
    threads = args.threads or max(1, 12 // k)  # 筆電 12 個實體核心(4 P + 8 E);cuda 不用(torch 執行緒照 deploy_pipeline 預設)
    barrier = Path(tempfile.mkdtemp(prefix="deploy_barrier_"))
    if args.util:
        start_util_log(args.util)
    procs = []
    for i in range(k):
        cmd = [sys.executable, "-m", "deployment.deploy_app", "run",  # 公開版: 從 repo 根目錄以模組執行
               *map(str, paths[i::k]), "--backend", args.backend,
               "--barrier", str(barrier), "--worker-id", str(i)]
        if args.backend == "notorch":
            cmd += ["--threads", str(threads)]
        if args.out:
            cmd += ["--out", args.out]
        if args.pipeline:
            cmd.append("--pipeline")
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"))
    while len(list(barrier.glob("ready_*"))) < k:
        if any(pr.poll() not in (None, 0) for pr in procs):
            raise SystemExit("worker 載入時失敗")
        time.sleep(0.05)
    (barrier / "go").touch()
    batches, mem = [], 0.0
    for pr in procs:
        for line in pr.stdout:
            if line.startswith(("IMAGE", "STARTUP")):
                print(line, end="", flush=True)
            elif line.startswith("BATCH"):
                batches.append(float(line.split()[3]))
            elif line.startswith("MEM"):
                mem += float(line.split()[2])
        if pr.wait():
            raise SystemExit(f"worker 失敗(代碼 {pr.returncode})")
    import shutil
    shutil.rmtree(barrier, ignore_errors=True)
    print(f"BATCH {len(paths)} 張 {max(batches):.1f} ms workers={k} backend={args.backend}"
          + (f" threads={threads}" if args.backend == "notorch" else ""), flush=True)
    print(f"MEM peak_wset_mb {mem:.0f} (各 worker 峰值合計)", flush=True)


def start_util_log(path):
    # 背景執行緒每秒記一列: 時間、各邏輯核心 CPU %、NVIDIA GPU 使用率 %(nvidia-smi 查不到就空白)
    import subprocess
    import threading
    import psutil

    def loop():
        with open(path, "w", encoding="utf-8") as f:
            n = psutil.cpu_count()
            f.write("t," + ",".join(f"cpu{i}" for i in range(n)) + ",gpu\n")
            psutil.cpu_percent(percpu=True)
            while True:
                time.sleep(1)
                cpu = psutil.cpu_percent(percpu=True)
                try:
                    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                         capture_output=True, text=True, timeout=2).stdout.strip()
                except Exception:
                    gpu = ""
                f.write(f"{time.perf_counter() - T0:.1f}," + ",".join(f"{c:.0f}" for c in cpu) + f",{gpu}\n")
                f.flush()
    threading.Thread(target=loop, daemon=True).start()


def main():
    args = parse()
    if args.mode == "run" and args.workers > 1:
        return run_workers(args)
    app = App(args.backend, args.ov_cache, args.upsample, args.cv2_threads, args.share_input, args.torch_threads,
              args.teeth_device, args.teeth_precision, args.threads, args.stage1_cores, args.unet_cores, args.gpu_batch,
              args.yolo_half, args.yolo_engine)
    if args.util:
        start_util_log(args.util)
    startup = (time.perf_counter() - T0) * 1e3
    print(f"STARTUP {startup:.1f} ms " + " ".join(f"{k}={v:.0f}" for k, v in app.load_ms.items()), flush=True)
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    def handle(p, r=None):
        r = r or app.run(p)
        print(f"IMAGE {r['pano']} {r['total_ms']:.1f} ms since_start {(time.perf_counter() - T0) * 1e3:.1f} ms", flush=True)
        if out:
            (out / f"{Path(p).stem}.json").write_text(json.dumps(r, ensure_ascii=False, default=str), encoding="utf-8")
        else:
            print(json.dumps(r, ensure_ascii=False, default=str))

    if args.mode == "run":
        paths = []
        for s in args.inputs:
            p = Path(s)
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
        if args.barrier:
            bd = Path(args.barrier)
            (bd / f"ready_{args.worker_id}").touch()
            while not (bd / "go").exists():
                time.sleep(0.005)
        a = time.perf_counter()
        for p, r in zip(paths, app.run_many(paths, args.pipeline)):
            handle(p, r)
        print(f"BATCH {len(paths)} 張 {(time.perf_counter() - a) * 1e3:.1f} ms", flush=True)
        try:
            import psutil
            print(f"MEM peak_wset_mb {psutil.Process().memory_info().peak_wset / 2**20:.0f}", flush=True)
        except Exception:
            pass
        return
    folder = Path(args.inputs[0])
    if args.warmup:
        a = time.perf_counter()
        app.run(args.warmup)
        print(f"WARMUP {(time.perf_counter() - a) * 1e3:.1f} ms", flush=True)
    seen, n = set(), 0
    print(f"READY 監看 {folder}", flush=True)
    while True:
        for p in sorted(q for q in folder.iterdir() if q.suffix.lower() in IMG_EXT and q.name not in seen):
            seen.add(p.name)
            # 等檔案寫完(大小穩定)
            size = -1
            while size != p.stat().st_size:
                size = p.stat().st_size
                time.sleep(0.05)
            handle(p)
            n += 1
            if args.max_images and n >= args.max_images:
                return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
