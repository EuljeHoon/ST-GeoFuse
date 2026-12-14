"""Generate the GeoSpatioGraph comparison and evaluation plan figure.

The chart uses illustrative expected values, not experimental results. Replace
R2_STABLE and R2_SHOCK after running the actual experiments.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Illustrative expected R^2 values (higher is better).
# The key hypothesis is that temporal graph reweighting helps most during shocks.
MODELS = [
    'TimesFM',
    'Static Embedding',
    'Static Graph',
    'GeoSpatioGraph (Ours)',
]
COLORS = ['#b0b0b0', '#5b8ff9', '#56a66d', '#e8503a']
R2_STABLE = [0.86, 0.88, 0.89, 0.90]
R2_SHOCK = [0.62, 0.68, 0.72, 0.80]

fig = plt.figure(figsize=(9, 8.2))
fig.suptitle('Comparison & Evaluation Plan', fontsize=16, fontweight='bold', y=0.98)

# ---------------------------------------------------------------------------
# Expected-gain bar chart
# ---------------------------------------------------------------------------
ax = fig.add_axes([0.10, 0.57, 0.82, 0.33])
groups = ['Stable period', 'Shock period']
x = [0, 1]
bar_w = 0.18
n_models = len(MODELS)
positions = []

for i, model in enumerate(MODELS):
    offset = (i - (n_models - 1) / 2) * bar_w
    bar_positions = [xi + offset for xi in x]
    positions.append(bar_positions)
    ax.bar(
        bar_positions,
        [R2_STABLE[i], R2_SHOCK[i]],
        width=bar_w,
        color=COLORS[i],
        label=model,
        edgecolor='white',
        linewidth=0.8,
    )

# Highlight the expected benefit of temporal reweighting over a static graph.
static_shock_x = positions[2][1]
dynamic_shock_x = positions[3][1]
ax.annotate(
    'Expected temporal gain',
    xy=(dynamic_shock_x, R2_SHOCK[3] + 0.015),
    xytext=(static_shock_x - 0.38, 0.93),
    fontsize=10.5,
    color=COLORS[3],
    fontweight='bold',
    arrowprops=dict(
        arrowstyle='->',
        color=COLORS[3],
        lw=2,
        connectionstyle='arc3,rad=-0.2',
    ),
)

ax.set_xticks(x)
ax.set_xticklabels(groups, fontsize=11)
ax.set_ylabel(r'$R^2$  (higher is better)', fontsize=11)
ax.set_ylim(0, 1.0)
ax.set_title('Forecast accuracy by regime  (illustrative expected results)', fontsize=11)
ax.legend(fontsize=8.5, loc='lower left', framealpha=0.9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)


def box(x0, y0, w, h, facecolor, edgecolor):
    """Draw a rounded figure-level text box."""
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle='round,pad=0.012,rounding_size=0.02',
        linewidth=1.4,
        edgecolor=edgecolor,
        facecolor=facecolor,
        transform=fig.transFigure,
        clip_on=False,
        zorder=1,
    )
    fig.patches.append(patch)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
box(0.06, 0.20, 0.42, 0.30, '#eef3ff', '#5b8ff9')
fig.text(0.08, 0.46, 'Methods', fontsize=12, fontweight='bold')
methods_lines = [
    ('#b0b0b0', 'TimesFM  (temporal only)'),
    ('#5b8ff9', 'Static Embedding  (PDFM as static feature)'),
    ('#56a66d', 'Static Graph  (fixed neighbor weights)'),
    ('#e8503a', 'GeoSpatioGraph  (temporal reweighting) — Ours'),
]
for j, (color, text) in enumerate(methods_lines):
    yy = 0.415 - j * 0.052
    fig.text(0.085, yy, '■', fontsize=12, color=color)
    fig.text(0.115, yy, text, fontsize=9.4)

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
box(0.52, 0.40, 0.42, 0.10, '#fff7e6', '#f0a92b')
fig.text(0.54, 0.465, 'Metrics', fontsize=12, fontweight='bold')
fig.text(
    0.54,
    0.425,
    'MAE  |  MAPE  |  $R^2$\nreported separately for stable vs. shock periods',
    fontsize=9.5,
    va='center',
)

# ---------------------------------------------------------------------------
# Success criteria
# ---------------------------------------------------------------------------
box(0.52, 0.16, 0.42, 0.20, '#eaf7ee', '#3ea56b')
fig.text(0.54, 0.32, 'Success Criteria', fontsize=12, fontweight='bold')
criteria = [
    'Dynamic graph > static graph during shocks',
    'Consistent gain across ≥ 3 random initializations',
    'Only the lightweight reweighting module is trained',
]
for j, criterion in enumerate(criteria):
    fig.text(0.545, 0.28 - j * 0.04, '✓  ' + criterion, fontsize=9.3, color='#2e7d4f')

output_path = 'comparison_evaluation_plan.png'
fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('Saved', output_path)
