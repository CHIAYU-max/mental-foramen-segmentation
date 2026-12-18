"""2026-12-11 不載入 torch / ultralytics 的部署版本(deploy_app.py --backend notorch)用的替身模組。

專案的輔助模組(compare_yolo_unet、pipeline_timing、mf_position…)在檔案開頭 import torch / ultralytics,
但部署流程實際用到的只有純 NumPy / OpenCV 的函式。install() 讓這些 import 拿到替身,import 完再 arm():
之後只要有任何程式碼真的呼叫到 torch / ultralytics(替身被呼叫或建立實例),就丟 RuntimeError,確定執行時完全沒有用到。
替身的每個屬性都是一個類別(metaclass 實作): 可以當成函式、裝飾器、基底類別、isinstance / issubclass 的第二個參數。
"""
import importlib.abc
import importlib.machinery
import sys
import types

PREFIXES = ("torch", "torchvision", "ultralytics", "segmentation_models_pytorch", "timm", "nncf")
ARMED = False
USED = []
_CACHE = {}


class StubMeta(type):
    def __getattr__(cls, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return stub(f"{cls._stub_name}.{attr}")

    def __call__(cls, *args, **kwargs):
        if ARMED:
            USED.append(cls._stub_name)
            raise RuntimeError(f"torch_stub: 執行時用到 {cls._stub_name}(這個版本不應該用到 torch / ultralytics)")
        # import 時的用法: 裝飾器原樣傳回函式,其餘(預設值、torch.device("cpu")…)傳回另一個替身
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return stub(f"{cls._stub_name}()")

    def __instancecheck__(cls, obj):
        return False

    def __subclasscheck__(cls, sub):
        return sub is cls

    def __iter__(cls):
        return iter(())

    def __bool__(cls):
        return False

    def __getitem__(cls, item):
        return cls


def stub(name):
    if name not in _CACHE:
        _CACHE[name] = StubMeta(name.rsplit(".", 1)[-1], (), {"_stub_name": name, "__module__": name.rsplit(".", 1)[0]})
    return _CACHE[name]


class StubModule(types.ModuleType):
    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return stub(f"{self.__name__}.{attr}")


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in PREFIXES:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = StubModule(spec.name)
        m.__path__ = []
        m.__version__ = "0.0.0"
        return m

    def exec_module(self, module):
        pass


def install():
    for name in list(sys.modules):
        if name.split(".")[0] in PREFIXES:
            raise RuntimeError(f"torch_stub.install(): {name} 已經真的載入了,要在 import 任何專案模組之前呼叫")
    sys.meta_path.insert(0, Finder())


def arm():
    global ARMED
    ARMED = True
