from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

try:
    from python_env_bootstrap import bootstrap_user_site
    bootstrap_user_site()
    from rknn_runtime_config import resolve_rknn_core_mask
except ImportError:
    resolve_rknn_core_mask = None


class RKNN_model_container():
    def __init__(self, model_path, target=None, device_id=None) -> None:
        from rknn.api import RKNN

        rknn = RKNN()

        # Direct Load RKNN Model
        rknn.load_rknn(model_path)

        print('--> Init runtime environment')
        if target==None:
            ret = rknn.init_runtime()
        else:
            ret = rknn.init_runtime(target=target, device_id=device_id)
        if ret != 0:
            print('Init runtime environment failed')
            exit(ret)
        print('done')
        
        self.rknn = rknn 

    def run(self, inputs, data_format=None):
        if isinstance(inputs, list) or isinstance(inputs, tuple):
            pass
        else:
            inputs = [inputs]

        result = self.rknn.inference(inputs=inputs, data_format=data_format)
    
        return result

    def release(self):
        self.rknn.release()


class RKNNLite_model_container():
    def __init__(self, model_path, core_mask=None) -> None:
        from rknnlite.api import RKNNLite

        rknn = RKNNLite()
        ret = rknn.load_rknn(model_path)
        if ret != 0:
            print('Load RKNN model failed')
            exit(ret)

        print('--> Init RKNNLite runtime environment')
        if core_mask is None:
            if resolve_rknn_core_mask is not None:
                core_mask, core_mask_name = resolve_rknn_core_mask(RKNNLite)
                print(f'--> RKNN NPU core mask: {core_mask_name} ({core_mask})')
            else:
                core_mask = RKNNLite.NPU_CORE_0
        ret = rknn.init_runtime(core_mask=core_mask)
        if ret != 0:
            print('Init RKNNLite runtime environment failed')
            exit(ret)
        print('done')

        self.rknn = rknn

    def run(self, inputs, data_format=None):
        if isinstance(inputs, list) or isinstance(inputs, tuple):
            pass
        else:
            inputs = [inputs]

        return self.rknn.inference(inputs=inputs, data_format=data_format)

    def release(self):
        self.rknn.release()
