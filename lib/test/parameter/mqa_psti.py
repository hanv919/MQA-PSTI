from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.mqa_psti.config import cfg, update_config_from_file


def parameters(yaml_name: str, epoch=None):
    params = TrackerParams()
    env = env_settings()
    # update default config from yaml file
    prj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    yaml_file = os.path.join(prj_dir, 'experiments/mqa_psti/%s.yaml' % yaml_name)
    
    update_config_from_file(yaml_file)
    params.cfg = cfg
    print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path
    epoch = cfg.TEST.EPOCH if epoch is None else int(epoch)
    relative_path = os.path.join(yaml_name, 'checkpoints', 'train', 'mqa_psti',
                                 yaml_name, f'MQAPSTI_ep{epoch:04d}.pth.tar')
    params.checkpoint = os.path.join(env.save_dir, relative_path)
    if not os.path.isfile(params.checkpoint) and getattr(env, 'check_dir', None):
        alternate_path = os.path.join(env.check_dir, relative_path)
        if os.path.isfile(alternate_path):
            params.checkpoint = alternate_path

    # whether to save boxes from all queries
    params.save_all_boxes = False

    return params
