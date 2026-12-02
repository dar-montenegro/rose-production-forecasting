"""Figures for the revised manuscript (PNG, 600 dpi)."""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import THR, AR, MG, CL, d, test, OUT
ROOTD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTF = os.path.join(ROOTD, 'figures'); IN = OUT; os.makedirs(OUTF, exist_ok=True)
BLUE, ORANGE, AQUA, GREY, DARK, YEL = '#2a78d6', '#eb6834', '#1baf7a', '#9a9993', '#52514e', '#eda100'
INK, INK2 = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8984', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'savefig.dpi': 600})
def save(fig, name): fig.savefig(f'{OUTF}/{name}.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
P = pd.read_csv(f'{IN}/predictions_all.csv')
A = pd.read_csv(f'{IN}/accuracy.csv'); A = A[A.period == 'full']; E = pd.read_csv(f'{IN}/economics.csv'); E = E[E.period == 'full']; T = pd.read_csv(f'{IN}/tau_selection.csv')
par = json.load(open(f'{IN}/economic_parameters.json'))

# ---------- study design ----------
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 42)
def box(x, y, w, h, txt, fc, ec, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=INK)
ax.annotate('', xy=(99, 34), xytext=(1, 34), arrowprops=dict(arrowstyle='->', color=DARK, lw=1))
box(2, 35.5, 20, 5, '2022\nlags and seasonal\nbaseline only', '#f1f0ec', GREY, 7.5)
box(23, 35.5, 50, 5, 'Development (targets 2 Jan 2023 – 30 Dec 2024)\nrolling-origin tuning, ablation, selection of k, τ, pulse timing and α', '#e3eefb', BLUE)
box(74, 35.5, 24, 5, 'Test (50 weeks)\n6 Jan – 15 Dec 2025\nmonthly re-training', '#fde9df', ORANGE)
ax.text(1, 29, 'Training designs (all re-trained monthly and evaluated on the same 50 test weeks)', fontsize=9.5, color=INK, weight='bold')
box(2, 19, 30, 7.5, 'D1  Three-cultivar model\ntrained on 3 cultivars (11 series)\napplied unchanged to 41 unseen cultivars', '#ffffff', DARK)
box(35, 19, 30, 7.5, 'D2  Cultivar-specific models\none RF and one GB per cultivar\n(44 cultivars)', '#ffffff', DARK)
box(68, 19, 30, 7.5, 'D3  Global model\none RF and one GB trained on\nall series (44 cultivars)', '#ffffff', DARK)
ax.text(1, 13, 'Forecast targets', fontsize=9.5, color=INK, weight='bold')
box(2, 3, 46, 7.5, 'Accuracy: next-week stems = learned base + α × pinch pulse\nMAE, RMSE, WAPE, MASE, MAPE; DM tests, block bootstrap, Holm', '#e3eefb', BLUE)
box(52, 3, 46, 7.5, 'Decision value: asymmetric loss, three surplus-discount scenarios\ncalibrated persistence, calibrated GB, quantile GB (τ)', '#e0f5ec', AQUA)
save(fig, 'fig1_study_design')

# ---------- accuracy by design (GB and RF) ----------
groups = [('original', 'Reference\n(3 cult., 11 series)'), ('new_in_domain', 'New, in domain\n(23 cult., 33 series)'),
          ('new_low_volume', 'New, low volume\n(23 cult., 27 series)')]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True); w = 0.26
for ax, alg, title in [(axs[0], 'GB', '(a) Gradient Boosting (change target)'), (axs[1], 'RF', '(b) Random Forest (level target)')]:
    for i, (gk, gl) in enumerate(groups):
        for j, (dz, lab, c) in enumerate([('D1', 'D1 three-cultivar', GREY), ('D2', 'D2 cultivar-specific', ORANGE), ('D3', 'D3 global', BLUE)]):
            v = A[(A.set == 'designs') & (A.group == gk) & (A.model == f'{alg}_{dz}')].skill_MAE.iloc[0]; vc = max(v, -9)
            ax.bar(i + (j - 1) * w, vc, w * 0.92, color=c, label=lab if i == 0 else None, edgecolor='white', linewidth=1)
            ax.text(i + (j - 1) * w, vc + (0.3 if v >= 0 else -0.3), f'{v:+.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=7.5, color=INK2)
    ax.axhline(0, color=DARK, lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels([g[1] for g in groups], fontsize=8)
    ax.set_title(title, loc='left', fontsize=10); ax.grid(axis='x', visible=False); ax.set_ylim(-11, 13)
axs[0].set_ylabel('MAE skill vs persistence (%)\n(bars clipped at −9%)')
fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3)
save(fig, 'fig3_accuracy_by_design')

# ---------- series skill vs volume ----------
per = P.assign(eP=(P.target_next - P.Persistence).abs(), e1=(P.target_next - P.GB_D1).abs(), e3=(P.target_next - P.RF_D3).abs()) \
       .groupby(['codigo', 'area']).agg(vol=('vol_dev', 'first'), eP=('eP', 'mean'), e1=('e1', 'mean'), e3=('e3', 'mean'), g=('grupo', 'first')).dropna()
per['s1'] = 100 * (1 - per.e1 / per.eP); per['s3'] = 100 * (1 - per.e3 / per.eP)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, col, title, c in [(axs[0], 's1', '(a) D1 three-cultivar GB', GREY), (axs[1], 's3', '(b) D3 global RF', BLUE)]:
    o = per.g == 'original'
    ax.scatter(per.vol[~o], per[col][~o].clip(-40, 30), s=26, color=c, alpha=0.85, edgecolor='white', linewidth=0.6, label='new cultivars')
    ax.scatter(per.vol[o], per[col][o].clip(-40, 30), s=40, marker='D', color=ORANGE, edgecolor='white', linewidth=0.6, label='reference cultivars')
    ax.axhline(0, color=DARK, lw=0.8); ax.axvline(THR, color=DARK, lw=0.8, ls='--'); ax.set_xscale('log')
    ax.set_xlabel('Mean weekly production in development (stems, log scale)'); ax.set_title(title, fontsize=10, loc='left')
    ax.text(2950, -38, 'smallest training series of D1', fontsize=7.5, color=INK2)
axs[0].set_ylabel('Series MAE skill vs persistence (%)\n(clipped at −40%)')
fig.legend(*axs[1].get_legend_handles_labels(), fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, 1.06), ncol=2)
save(fig, 'fig4_series_skill_volume')

# ---------- importance ----------
I = pd.read_csv(f'{IN}/permutation_importance_dev.csv')
names = {'prod_t': 'Production, week t', 'prod_lag_12': 'Production lag 12', 'prod_lag_8': 'Production lag 8', 'prod_lag_1': 'Production lag 1',
         'prod_mean_4': '4-week mean production', 'delta_prod_lag_1': 'Weekly change, lag 1', 'est_temperatura_min': 'Station min. temperature',
         'delta_prod_t': 'Weekly change, week t', 'prod_mean_8': '8-week mean production', 'prod_lag_3': 'Production lag 3',
         'est_rad_solar_promedio': 'Mean solar radiation', 'delta_prod_lag_4': 'Weekly change, lag 4', 'sen_humedad_promedio': 'Greenhouse humidity',
         'est_temperatura_promedio': 'Station mean temperature', 'n_plantas': 'Number of plants', 'est_precipitacion_sum': 'Precipitation', 'pinch_sum_16': 'Pinches, 16-week sum', 'pinch': 'Pinches, week t', 'edad_registro': 'Crop age', 'prod_std_12': '12-week SD production', 'prod_std_4': '4-week SD production', 'delta_prod_lag_2': 'Weekly change, lag 2', 'pinch_sum_8': 'Pinches, 8-week sum', 'prod_lag_2': 'Production lag 2', 'prod_lag_4': 'Production lag 4', 'prod_mean_12': '12-week mean production', 'm3': 'Irrigation volume', 'gdd_sum_16': 'GDD, 16-week sum', 'prod_std_8': '8-week SD production', 'est_temperatura_max': 'Station max. temperature', 'prod_cycle_lag': 'Production one cycle before', 'r_cal': 'Calendar growth (previous years)', 'pulse_change': 'Change in pinch pulse', 'pinch_exp_change': 'Change in pinch-expected prod.', 'pulse_t1': 'Pinch pulse, week t+1', 'pulse_t': 'Pinch pulse, week t', 'pinch_exp_t1': 'Pinch-expected prod., t+1', 'pinch_exp_t2': 'Pinch-expected prod., t+2', 'pinch_exp_t': 'Pinch-expected prod., t', 'weeks_to_valentine': 'Weeks to Valentine', 'cycle_weeks': 'Cycle length'}

gcol = lambda f: ORANGE if f in AR else (AQUA if f in CL else (BLUE if f in ('r_cal', 'weeks_to_valentine') else YEL))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.75))
g = I[I.kind == 'group'].set_index('feature').loc[['Production history', 'Climate', 'Management']].rename(index={'Management': 'Management, cycle\nand pinch pulse'})
axs[0].barh(range(3)[::-1], g.increase_MAE, xerr=g.sd, color=[ORANGE, AQUA, YEL], edgecolor='white', capsize=3)
axs[0].set_yticks(range(3)[::-1]); axs[0].set_yticklabels(g.index); axs[0].set_xlabel('Increase in MAE (stems)'); axs[0].set_title('(a) Predictor groups', loc='left', fontsize=10)
s = I[I.kind == 'single'].sort_values('increase_MAE', ascending=False).head(12)[::-1]
axs[1].barh(range(len(s)), s.increase_MAE, xerr=s.sd, color=[gcol(f) for f in s.feature], edgecolor='white', capsize=2)
axs[1].set_yticks(range(len(s))); axs[1].set_yticklabels([names.get(f, f) for f in s.feature], fontsize=8.5)
axs[1].set_xlabel('Increase in MAE (stems)'); axs[1].set_title('(b) Top 12 individual predictors', loc='left', fontsize=10)
for a_ in axs: a_.grid(axis='y', visible=False)
save(fig, 'fig_importance')

# ---------- tau selection ----------
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
for sc, c, lab in [('S10', BLUE, '10% discount'), ('S20', AQUA, '20% discount'), ('S30', ORANGE, '30% discount')]:
    t = T[T.scenario == sc]; lo, hi = par[sc]['tau_theory']
    axs[0].plot(t.tau, t.cv_loss / t.cv_loss.min(), color=c, lw=2, marker='o', ms=4.5, mec='white', label=lab)
    axs[0].axvspan(lo, hi, color=c, alpha=0.15, lw=0)
    axs[0].scatter([par[sc]['tau_star']], [1], s=70, color=c, edgecolor=INK, zorder=5)
axs[0].set_xlabel('Quantile level τ'); axs[0].set_ylabel('Validation loss / minimum'); axs[0].set_ylim(0.95, 1.8)
axs[0].set_title('(a) Economic loss by scenario', loc='left', fontsize=10); axs[0].legend(fontsize=8)
t = T[T.scenario == 'S10']
axs[1].plot(t.tau, t.cv_MAE, color=DARK, lw=2, marker='o', ms=4.5, mec='white')
axs[1].set_xlabel('Quantile level τ'); axs[1].set_ylabel('Validation MAE (stems)'); axs[1].set_title('(b) Point accuracy', loc='left', fontsize=10)
save(fig, 'fig5_tau_selection')

# ---------- economic savings by scenario ----------
items = [('best_PC', 'Calibrated persistence', DARK), ('RF_D3', 'Global RF (accuracy)', ORANGE), ('GB_D3', 'Global GB (accuracy)', BLUE), ('GBcal', 'Calibrated global GB', AQUA), ('QGB', 'Quantile global GB', YEL)]
fig, ax = plt.subplots(figsize=(9, 3.9)); w = 0.16
for i, sc in enumerate(['S10', 'S20', 'S30']):
    Q = E[(E.scenario == sc) & (E.group == 'all')].set_index('model')
    bp = Q.best_PC.iloc[0]
    for j, (k, lab, c) in enumerate(items):
        m = bp if k == 'best_PC' else (k if k in ('GB_D3', 'RF_D3') else f'{k}_{sc}')
        v = Q.loc[m, 'saving_vs_persistence']
        ax.bar(i + (j - 2) * w, v, w * 0.92, color=c, edgecolor='white', label=lab if i == 0 else None)
        ax.text(i + (j - 2) * w, v + 0.6, f'{v:.1f}', ha='center', fontsize=7.5, color=INK2)
ax.set_xticks(range(3)); ax.set_xticklabels(['10% surplus discount\n(r ≈ 0.26)', '20% surplus discount\n(r ≈ 0.47)', '30% surplus discount\n(r ≈ 0.68)'])
ax.set_ylabel('Loss reduction vs persistence (%)'); ax.grid(axis='x', visible=False)
ax.legend(fontsize=8, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.18))
save(fig, 'fig6_economic_scenarios')

# ---------- cost-ratio map ----------
M = pd.read_csv(f'{IN}/cost_ratio_map.csv')
fig, ax = plt.subplots(figsize=(7.6, 4))
for col, lab, c, ls in [('saving_PC', 'Calibrated persistence', DARK, '-'), ('saving_GB', 'Global GB (accuracy)', BLUE, '--'), ('saving_GBcal', 'Calibrated global GB', AQUA, '-')]:
    ax.plot(M.r, M[col], color=c, lw=2, ls=ls, marker='o', ms=5, mec='white', label=lab)
ax.axvspan(0.244, 0.698, color='#e0f5ec', alpha=0.7, lw=0); ax.text(0.26, 3, 'surplus-discount\nscenarios', fontsize=7.5, color=INK2)
ax.set_xscale('log'); ax.set_xlabel('Cost ratio r = c$_u$ / c$_o$ (log scale)'); ax.set_ylabel('Loss reduction vs persistence (%)')
ax.axhline(0, color=DARK, lw=0.8); ax.legend(fontsize=8.5, loc='upper center')
save(fig, 'fig7_cost_ratio_map')

# ---------- series overview (volume panel uses development-period volume) ----------

grp = test.groupby(['codigo', 'area'])['grupo'].first()
D = d.join(grp, on=['codigo', 'area']).dropna(subset=['grupo'])
fig, axs = plt.subplots(2, 1, figsize=(9.5, 6.2), gridspec_kw=dict(height_ratios=[1.3, 1]))
tot = D.groupby(['fecha', 'grupo'])['p_bruta'].sum().unstack() / 1000
for gk, lab, c in [('original', 'Reference cultivars (11 series)', ORANGE), ('new_in_domain', 'New cultivars, in volume domain (33)', BLUE), ('new_low_volume', 'New cultivars, low volume (27)', AQUA)]:
    axs[0].plot(tot.index, tot[gk], color=c, lw=1.6, label=lab)
yl = axs[0].get_ylim()
axs[0].axvspan(pd.Timestamp('2022-12-26'), pd.Timestamp('2024-12-23'), color='#e3eefb', alpha=0.5, lw=0)
axs[0].axvspan(pd.Timestamp('2024-12-30'), pd.Timestamp('2025-12-08'), color='#fde9df', alpha=0.6, lw=0)
axs[0].text(pd.Timestamp('2023-01-10'), yl[1] * 0.97, 'development', fontsize=8, color=INK2, va='top')
axs[0].text(pd.Timestamp('2025-01-08'), yl[1] * 0.97, 'test', fontsize=8, color=INK2, va='top')
axs[0].set_ylabel('Weekly production\n(thousand stems)'); axs[0].set_title('(a) Total weekly gross production by group', loc='left', fontsize=10)
axs[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
vm = test.groupby(['codigo', 'area']).agg(v=('vol_dev', 'first'), g=('grupo', 'first')).dropna()
bins = np.logspace(np.log10(vm.v.min() * 0.9), np.log10(vm.v.max() * 1.1), 22)
axs[1].hist([vm.v[vm.g == 'new_low_volume'], vm.v[vm.g == 'new_in_domain'], vm.v[vm.g == 'original']], bins=bins, stacked=True,
            color=[AQUA, BLUE, ORANGE], edgecolor='white', linewidth=0.8)
axs[1].set_xscale('log'); axs[1].axvline(THR, color=DARK, ls='--', lw=0.8)
axs[1].text(THR * 1.04, axs[1].get_ylim()[1] * 0.85, f'{THR:,.0f} stems/week', fontsize=8, color=INK2)
axs[1].set_xlabel('Mean weekly production of the series in the development period (stems, log scale)'); axs[1].set_ylabel('Number of series')
axs[1].set_title('(b) Distribution of series volume', loc='left', fontsize=10)
plt.tight_layout(); save(fig, 'fig_series_overview')
# ---------- Valentine's peak ----------
AF = pd.read_csv(f'{IN}/accuracy.csv')
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
P['target_date'] = pd.to_datetime(P['target_date'])
W = P[(P.target_date >= '2024-12-30') & (P.target_date <= '2025-03-31')].groupby('target_date')[['target_next', 'Persistence', 'RF_D3', 'GB_D3']].sum() / 1000
axs[0].axvspan(pd.Timestamp('2025-01-03'), pd.Timestamp('2025-02-06'), color='#fde9df', alpha=0.7, lw=0)
axs[0].plot(W.index, W.target_next, color=INK, lw=2.2, marker='o', ms=4, label='Observed')
axs[0].plot(W.index, W.Persistence, color=GREY, lw=1.6, ls='--', label='Persistence')
axs[0].plot(W.index, W.RF_D3, color=BLUE, lw=1.6, label='D3 global RF')
axs[0].plot(W.index, W.GB_D3, color=ORANGE, lw=1.6, label='D3 global GB')
axs[0].set_ylabel('Total weekly production\n(thousand stems)'); axs[0].set_title('(a) Valentine peak, target weeks Jan–Mar 2025', loc='left', fontsize=10)
axs[0].legend(fontsize=7.5, loc='upper right'); axs[0].tick_params(axis='x', labelsize=7.5, rotation=30)
mods = [('GB_D1', 'GB D1'), ('RF_D2', 'RF D2'), ('GB_D2', 'GB D2'), ('GB_D3', 'GB D3'), ('RF_D3', 'RF D3')]
for k, (per, c, lab) in enumerate([('valentine', ORANGE, 'Valentine window (5 weeks)'), ('rest', BLUE, 'Rest of the test (45 weeks)')]):
    v = [AF[(AF.set == 'designs') & (AF.period == per) & (AF.group == 'all') & (AF.model == m)].skill_MAE.iloc[0] for m, _ in mods]
    axs[1].bar(np.arange(len(mods)) + (k - 0.5) * 0.38, v, 0.36, color=c, label=lab, edgecolor='white')
    for i, x in enumerate(v): axs[1].text(i + (k - 0.5) * 0.38, x + (0.3 if x >= 0 else -0.3), f'{x:+.1f}', ha='center', va='bottom' if x >= 0 else 'top', fontsize=7, color=INK2)
axs[1].axhline(0, color=DARK, lw=0.8); axs[1].set_xticks(range(len(mods))); axs[1].set_xticklabels([l for _, l in mods], fontsize=8.5)
axs[1].set_ylabel('MAE skill vs persistence (%)'); axs[1].set_title('(b) Skill by period, all series', loc='left', fontsize=10)
axs[1].legend(fontsize=7.5, loc='upper left'); axs[1].grid(axis='x', visible=False); axs[1].set_ylim(-3, 26)
plt.tight_layout(); save(fig, 'fig_valentine')
# ---------- pinch pulse timing (development years and 2025) ----------
Dd = d[['codigo', 'area', 'fecha', 'p_bruta', 'pinch_exp_t', 'pulse_t']].rename(columns={'pinch_exp_t': 'E0', 'pulse_t': 'E-1'})
tt = Dd.groupby('fecha')[['p_bruta', 'E0', 'E-1']].sum() / 1000
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, y0 in zip(axs, ['2023', '2024', '2025']):
    w = tt.loc[f'{int(y0)-1}-12-19':f'{y0}-02-27']
    ax.plot(w.index, w.p_bruta, color=INK, lw=2, marker='o', ms=3.5, label='Observed production')
    ax.plot(w.index, w.p_bruta.iloc[0] + w['E0'], color=GREY, lw=1.6, ls='--', label='Base + pulse, nominal cycle')
    ax.plot(w.index, w.p_bruta.iloc[0] + w['E-1'], color=BLUE, lw=1.6, label='Base + pulse, cycle − 1 week')
    ax.set_title(f'Valentine {y0}' + (' (test)' if y0 == '2025' else ' (development)'), loc='left', fontsize=9.5); ax.tick_params(axis='x', labelsize=7, rotation=35)
axs[0].set_ylabel('Weekly production\n(thousand stems)'); axs[0].legend(fontsize=7, loc='upper left')
plt.tight_layout(); save(fig, 'fig_pulse_timing')
print(sorted(os.listdir(OUTF)))
