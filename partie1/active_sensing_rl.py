import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from stable_baselines3 import PPO

# 1. Charger les données et entraîner les classifieurs RGB / Spectre
df = pd.read_csv(r"C:\Users\user\Documents\X-HEC\Projet Advanced AI\spectralwaste_reduit\objects.csv")

rgb_cols = [
    "r_mean",
    "r_std",
    "g_mean",
    "g_std",
    "b_mean",
    "b_std",
    "area_px",
    "bbox_h",
    "bbox_w",
]
spec_cols = [f"band{i:02d}" for i in range(27)] + ["spec_std_mean"]
all_cols = rgb_cols + spec_cols

classes = sorted(df["class_name"].unique())
label_map = {c: i for i, c in enumerate(classes)}
df["label"] = df["class_name"].map(label_map)

train_df = df[df["split"] == "train"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)
y_tr = train_df["label"].values
y_test = test_df["label"].values

clf_rgb = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
)
clf_rgb.fit(train_df[rgb_cols], y_tr)

clf_spec = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
)
clf_spec.fit(train_df[all_cols], y_tr)


def get_stats(probs):
  p_clip = np.clip(probs, 1e-12, 1.0)
  k = probs.shape[1]
  entropy = -np.sum(p_clip * np.log(p_clip), axis=1) / np.log(k)
  max_p = np.max(probs, axis=1)
  pred = np.argmax(probs, axis=1)
  return max_p, entropy, pred


# Prédictions hors-échantillon (OOF) sur train pour éviter que l'agent triche
gkf = GroupKFold(n_splits=5)
probs_rgb_oof = np.zeros((len(train_df), len(classes)))
probs_spec_oof = np.zeros((len(train_df), len(classes)))

for tr_idx, va_idx in gkf.split(train_df, y_tr, groups=train_df["scene"]):
  m_rgb = RandomForestClassifier(
      n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
  )
  m_rgb.fit(train_df.loc[tr_idx, rgb_cols], y_tr[tr_idx])
  probs_rgb_oof[va_idx] = m_rgb.predict_proba(train_df.loc[va_idx, rgb_cols])

  m_spec = RandomForestClassifier(
      n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
  )
  m_spec.fit(train_df.loc[tr_idx, all_cols], y_tr[tr_idx])
  probs_spec_oof[va_idx] = m_spec.predict_proba(train_df.loc[va_idx, all_cols])

maxp_tr, ent_tr, pred_rgb_tr = get_stats(probs_rgb_oof)
_, _, pred_spec_tr = get_stats(probs_spec_oof)

maxp_te, ent_te, pred_rgb_te = get_stats(clf_rgb.predict_proba(test_df[rgb_cols]))
_, _, pred_spec_te = get_stats(clf_spec.predict_proba(test_df[all_cols]))

log_area_tr = np.log1p(train_df["area_px"].values)
area_mean, area_std = log_area_tr.mean(), log_area_tr.std() + 1e-8


def build_obs(df_sub, maxp, ent, pred_rgb):
  area_norm = (np.log1p(df_sub["area_px"].values) - area_mean) / area_std
  pred_norm = pred_rgb / max(len(classes) - 1, 1)
  return np.column_stack([ent, maxp, area_norm, pred_norm]).astype(np.float32)


X_tr_rl = build_obs(train_df, maxp_tr, ent_tr, pred_rgb_tr)
X_te_rl = build_obs(test_df, maxp_te, ent_te, pred_rgb_te)


# 2. Environnement Gymnasium : 1 étape = 1 objet, action 0 = RGB, action 1 = Spectre
class ActiveSensingEnv(gym.Env):

  def __init__(self, X_obs, pred_rgb, pred_spec, y_true, swir_cost=0.20):
    super().__init__()
    self.X_obs = X_obs
    self.pred_rgb = pred_rgb
    self.pred_spec = pred_spec
    self.y_true = y_true
    self.swir_cost = swir_cost
    self.idx = 0

    self.observation_space = spaces.Box(
        low=-10.0, high=10.0, shape=(4,), dtype=np.float32
    )
    self.action_space = spaces.Discrete(2)

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.idx = int(self.np_random.integers(0, len(self.y_true)))
    return self.X_obs[self.idx], {}

  def step(self, action):
    final_pred = (
        self.pred_spec[self.idx] if action == 1 else self.pred_rgb[self.idx]
    )
    cost = self.swir_cost if action == 1 else 0.0
    cls_reward = 1.0 if final_pred == self.y_true[self.idx] else -1.0
    reward = float(cls_reward - cost)

    obs = self.X_obs[self.idx].copy()
    return obs, reward, True, False, {}


# 3. Entraîner PPO et évaluer sur TEST
swir_cost = 0.10
env_train = ActiveSensingEnv(
    X_tr_rl, pred_rgb_tr, pred_spec_tr, y_tr, swir_cost=swir_cost
)
model_rl = PPO("MlpPolicy", env_train, verbose=0, seed=42)
model_rl.learn(total_timesteps=60_000)

actions_te = []
for i in range(len(test_df)):
  act, _ = model_rl.predict(X_te_rl[i], deterministic=True)
  actions_te.append(int(act))
actions_te = np.array(actions_te)
pred_rl_te = np.where(actions_te == 1, pred_spec_te, pred_rgb_te)

print("\n=== COMPARAISON SUR TEST (580 objets) ===")
print(
    "Toujours RGB     | Acc:"
    f" {accuracy_score(y_test, pred_rgb_te):.3f} | BalAcc:"
    f" {balanced_accuracy_score(y_test, pred_rgb_te):.3f} | MacroF1:"
    f" {f1_score(y_test, pred_rgb_te, average='macro', zero_division=0):.3f} |"
    " Spectre: 0.0%"
)
print(
    f"Agent RL (PPO)   | Acc: {accuracy_score(y_test, pred_rl_te):.3f} | BalAcc:"
    f" {balanced_accuracy_score(y_test, pred_rl_te):.3f} | MacroF1:"
    f" {f1_score(y_test, pred_rl_te, average='macro', zero_division=0):.3f} |"
    f" Spectre: {100*np.mean(actions_te):.1f}%"
)
print(
    "Toujours Spectre | Acc:"
    f" {accuracy_score(y_test, pred_spec_te):.3f} | BalAcc:"
    f" {balanced_accuracy_score(y_test, pred_spec_te):.3f} | MacroF1:"
    f" {f1_score(y_test, pred_spec_te, average='macro', zero_division=0):.3f} |"
    " Spectre: 100.0%"
)

if np.any(actions_te == 0):
  print(
      "Entropie RGB moyenne quand RL garde RGB (0)   :",
      round(float(np.mean(ent_te[actions_te == 0])), 3),
  )
if np.any(actions_te == 1):
  print(
      "Entropie RGB moyenne quand RL active Spectre(1):",
      round(float(np.mean(ent_te[actions_te == 1])), 3),
  )