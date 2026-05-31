import argparse
import sys
import os
import csv
import random

sys.path.insert(0, 'src')
from robot import Robot

from robot import RandomAgent as _RandomAgent
from robot import DQNAgent as _DQNAgent



def next_point_after(total, interval, max_ep):
    if not interval or interval <= 0:
        return max_ep
    return min(((total // interval) + 1) * interval, max_ep)

def is_interval(point, interval):
    if not interval or interval <= 0:
        return False
    return point % interval == 0


def main():
    parser = argparse.ArgumentParser(description='Train DQN for Dots and Boxes')
    parser.add_argument('--points', type=int, default=6, help='number of points per side (default: 6)')
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--save_path', type=str, default='models/dqn.pth')
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--checkpoint_interval', type=int, default=0, help='save checkpoint every N episodes (0 disables)')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints', help='directory to store checkpoints')
    parser.add_argument('--eval_interval', type=int, default=0, help='run evaluation every N episodes (0 disables)')
    parser.add_argument('--eval_games', type=int, default=100, help='number of self-play games during evaluation')
    parser.add_argument('--opponent', choices=['random', 'checkpoint'], default='random', help='opponent type for training')
    parser.add_argument('--resume', type=str, default=None, help='path to checkpoint to resume training from')

    args = parser.parse_args()

    robot = Robot(args.points, agent_type='dqn')

    if args.resume:
        if os.path.exists(args.resume):
            robot.load_model(args.resume)
            print(f"Resumed training from checkpoint: {args.resume}")
            current_episode = int(os.path.splitext(os.path.basename(args.resume))[0].split('_ep')[-1])
        else:
            print(f"Checkpoint path {args.resume} does not exist. Exit.")
            return
    else:
        current_episode = 0

    # prepare checkpoint and eval outputs
    if args.checkpoint_interval and args.checkpoint_interval > 0:
        os.makedirs(args.checkpoint_dir, exist_ok=True)

    max_ep = args.episodes
    print(f"Starting training for {max_ep} episodes")
    # opponent checkpoint pool (paths)
    best_checkpoint = None
    opponent_pool = []
    if args.opponent == 'checkpoint' and os.path.exists(args.checkpoint_dir):
        # load existing checkpoints in directory
        files = [os.path.join(args.checkpoint_dir, f) for f in os.listdir(args.checkpoint_dir) if f.endswith('.pth')]
        files.sort()
        opponent_pool.extend(files)

    while current_episode < max_ep:
        # determine next stop point so we can checkpoint/eval at the right times
        next_cp = next_point_after(current_episode, args.checkpoint_interval, max_ep)
        next_ev = next_point_after(current_episode, args.eval_interval, max_ep)
        next_stop = min(next_cp, next_ev, max_ep)
        # if both intervals disabled, next_stop will be max_ep
        chunk = max(1, next_stop - current_episode)

        # run chunk episodes
    
        if not opponent_pool:
            opp_agent = _RandomAgent()
        else:
            # sample an opponent checkpoint from pool
            opp_path = random.choice(opponent_pool)
            print(f"Using checkpoint opponent: {opp_path} for next {chunk} episodes")
            opp_agent = _DQNAgent(args.points)
            opp_agent.load(opp_path)
            # make opponent deterministic
            opp_agent.epsilon = 0.01
        stats = robot.train_against_opponent(opponent_agent=opp_agent, episodes=chunk, batch_size=args.batch_size, save_path=None, log_interval=args.log_interval)

        current_episode += chunk

        # checkpoint
        if is_interval(current_episode, args.checkpoint_interval):
            ckpt_path = os.path.join(args.checkpoint_dir, f'model_ep{current_episode}.pth')
            robot.save_model(ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")
            # add to opponent pool if using checkpoint opponents
            if args.opponent == 'checkpoint':
                opponent_pool.append(ckpt_path)

        # evaluation
        if is_interval(current_episode, args.eval_interval):
            if not best_checkpoint:
                opp_agent = _RandomAgent()
            else:
                opp_agent = _DQNAgent(args.points)
                opp_agent.load(best_checkpoint)
            eval_stats = robot.evaluate_against_opponent(opponent_agent=opp_agent, games=args.eval_games)
            wins = eval_stats.get('win', 0)
            losses = eval_stats.get('loss', 0)
            draws = eval_stats.get('draw', 0)
            win_rate = wins / float(args.eval_games) if args.eval_games > 0 else 0.0
            print(f"Eval at episode {current_episode} with {'random' if not best_checkpoint else best_checkpoint}: win={wins} loss={losses} draw={draws} win_rate={win_rate:.3f}")
            if win_rate > 0.5:
                best_checkpoint = ckpt_path
                print(f"New best model at {best_checkpoint}")

            opp_agent = _RandomAgent()  # reset opponent to random for next training chunk
            eval_stats = robot.evaluate_against_opponent(opponent_agent=opp_agent, games=args.eval_games)
            wins = eval_stats.get('win', 0)
            losses = eval_stats.get('loss', 0)
            draws = eval_stats.get('draw', 0)
            win_rate = wins / float(args.eval_games) if args.eval_games > 0 else 0.0
            print(f"Eval at episode {current_episode} against random: win={wins} loss={losses} draw={draws} win_rate={win_rate:.3f}")

    print('Training finished.')


if __name__ == '__main__':
    main()
