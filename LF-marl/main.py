from env import PanicEnv
import os
from tensorboardX import SummaryWriter

from common.utils import create_log_dir, print_args, set_global_seeds
from arguments import get_args
from train import train
from test import test


def main(num_agents):
    args = get_args()

    # basic settings
    args.num_agents = num_agents
    args.load_model = None
    args.save_video = True              # 训练时保存视频
    args.evaluate = True               # 训练模式
    args.render = False                 # 评估时渲染动画

    args.max_frames = 20000
    args.update_target = 400
    args.batch_size = 128
    args.lr = 1e-4
    args.gamma = 0.99

    print_args(args)

    log_dir = create_log_dir(args)
    if not args.evaluate:
        writer = SummaryWriter(log_dir)

    env = PanicEnv(num_agents=args.num_agents, load_agents=True, read_agents=True, render=args.render)

    set_global_seeds(args.seed)

    if args.evaluate:
        # 测试时需要修改：args.load_model、args.evaluate=True、read_agents=True
        test(env, args)
        return

    train(env, args, writer)

    writer.export_scalars_to_json(os.path.join(log_dir, "all_scalars.json"))
    writer.close()


if __name__ == "__main__":
    main(num_agents=80)
