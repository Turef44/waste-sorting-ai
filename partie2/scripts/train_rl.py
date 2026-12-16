"""Phase RL : entraîne un agent PPO qui règle la saisie déchet par déchet, puis le compare au
contrôleur classique (action nulle) sur les mêmes épisodes.

    pip install stable-baselines3
    python scripts/train_rl.py --steps 20000      # ~1 h sur un portable
    python scripts/train_rl.py --eval-only        # compare uniquement la référence (sans entraînement)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from wastesim.env import ConveyorPickEnv


def evaluate(policy, episodes=20, seed=1000, **env_kw):
    env = ConveyorPickEnv(**env_kw)
    outcomes, returns = [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        done, ret = False, 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            ret += r
        outcomes += [r["outcome"] for r in info["results"]]
        returns.append(ret)
    o = np.array(outcomes)
    return dict(retour_moyen=float(np.mean(returns)), tri_correct=float((o == "correct_bin").mean()), n=len(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--speed", type=float, nargs=2, default=(0.3, 0.5), help="plage de vitesses du tapis")
    args = ap.parse_args()
    env_kw = dict(belt_speed=tuple(args.speed))

    baseline = evaluate(lambda o: np.zeros(6), args.eval_episodes, **env_kw)
    print("Contrôleur classique :", baseline)
    if args.eval_only:
        return
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", ConveyorPickEnv(**env_kw), n_steps=256, batch_size=64, gamma=0.9,
                learning_rate=3e-4, verbose=1, seed=0)
    model.learn(total_timesteps=args.steps)
    out = ROOT / "results" / "ppo_pick_params"
    model.save(out)
    rl = evaluate(lambda o: model.predict(o, deterministic=True)[0], args.eval_episodes, **env_kw)
    print("Agent PPO           :", rl)


if __name__ == "__main__":
    main()
