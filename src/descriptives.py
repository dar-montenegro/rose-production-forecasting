import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
BLUE, ORANGE, AQUA, GREY, DARK, INK2 = '#2a78d6', '#eb6834', '#1baf7a', '#9a9993', '#52514e', '#52514e'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 600})
grp = test.groupby(['codigo', 'area'])['grupo'].first()
D = d[d['target_next'].notna() | True].join(grp, on=['codigo', 'area']).dropna(subset=['grupo'])
D = D[D['fecha'] >= '2022-01-03']
rows = []
for g, lab in [('original', 'Reference cultivars'), ('new_in_domain', 'New, in volume domain'), ('new_low_volume', 'New, low volume'), (None, 'All')]:
    Q = D if g is None else D[D.grupo == g]
    s = Q.groupby(['codigo', 'area'])['p_bruta']
    wc = Q.groupby(['codigo', 'area'])['p_bruta'].apply(lambda x: (x.diff().abs() / x.shift()).replace([np.inf], np.nan).median())
    ac = Q.groupby(['codigo', 'area'])['p_bruta'].apply(lambda x: x.autocorr(1))
    rows.append(dict(group=lab, cultivars=Q.codigo.nunique(), series=s.ngroups, weeks=len(Q), mean=Q.p_bruta.mean(), median=Q.p_bruta.median(),
                     sd=Q.p_bruta.std(), series_mean_min=s.mean().min(), series_mean_max=s.mean().max(),
                     cv_within=(s.std() / s.mean()).median() * 100, median_abs_weekly_change=100 * wc.median(), lag1_autocorr=ac.median()))
t = pd.DataFrame(rows); t.to_csv(f'{OUT}/descriptives.csv', index=False); print(t.round(2).to_string(index=False))
fig, axs = plt.subplots(2, 1, figsize=(9.5, 6.2), gridspec_kw=dict(height_ratios=[1.3, 1]))
tot = D.groupby(['fecha', 'grupo'])['p_bruta'].sum().unstack() / 1000
for g, lab, c in [('original', 'Reference cultivars (11 series)', ORANGE), ('new_in_domain', 'New cultivars, in volume domain (33)', BLUE), ('new_low_volume', 'New cultivars, low volume (27)', AQUA)]:
    axs[0].plot(tot.index, tot[g], color=c, lw=1.6, label=lab)
axs[0].axvspan(pd.Timestamp('2022-12-26'), pd.Timestamp('2025-02-17'), color='#e3eefb', alpha=0.5, lw=0)
axs[0].axvspan(pd.Timestamp('2025-02-24'), pd.Timestamp('2025-12-08'), color='#fde9df', alpha=0.6, lw=0)
axs[0].text(pd.Timestamp('2023-01-10'), axs[0].get_ylim()[1]*0.95, 'development', fontsize=8, color=INK2, va='top')
axs[0].text(pd.Timestamp('2025-03-05'), axs[0].get_ylim()[1]*0.95, 'test', fontsize=8, color=INK2, va='top')
axs[0].set_ylabel('Weekly production\n(thousand stems)'); axs[0].set_title('(a) Total weekly gross production by group', loc='left', fontsize=10)
axs[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
vm = D.groupby(['codigo', 'area']).agg(v=('p_bruta', 'mean'), g=('grupo', 'first'))
bins = np.logspace(np.log10(vm.v.min()*0.9), np.log10(vm.v.max()*1.1), 22)
axs[1].hist([vm.v[vm.g == 'new_low_volume'], vm.v[vm.g == 'new_in_domain'], vm.v[vm.g == 'original']], bins=bins, stacked=True,
            color=[AQUA, BLUE, ORANGE], edgecolor='white', linewidth=0.8)
axs[1].set_xscale('log'); axs[1].axvline(THR, color=DARK, ls='--', lw=0.8); axs[1].text(THR*1.04, axs[1].get_ylim()[1]*0.85, f'{THR:,.0f} stems/week', fontsize=8, color=INK2)
axs[1].set_xlabel('Mean weekly production of the series, 2022–2025 (stems, log scale)'); axs[1].set_ylabel('Number of series')
axs[1].set_title('(b) Distribution of series volume', loc='left', fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(OUT), 'figures', 'fig_series_overview_descriptive.png'), bbox_inches='tight', facecolor='white')
