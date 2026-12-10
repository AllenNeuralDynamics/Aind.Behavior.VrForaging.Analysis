"""Per-mouse evaluation report from the start of training, independent of any notebook.

Loads every session of the chosen mice (parsed sessions are cached), summarizes them and writes one interactive HTML page.

Run the report server so anyone can open the page and press its Rerun button to load new sessions and rebuild it:

    python -m aind_vr_foraging_analysis.utils.reports.per_mouse_report --host 0.0.0.0 --port 8791

then open http://<this machine>:8791 in a browser. Only the machine that runs the server needs access to the data.
"""
import argparse
import http.server
import json
import os
import pickle
import threading
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aind_vr_foraging_analysis.utils.parsing import data_access

pd.options.mode.chained_assignment = None
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter('ignore', UserWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)

color1 = '#d95f02'
color2 = '#1b9e77'
color3 = '#7570b3'

# Where the page and the session cache are written, and what is loaded by default
OUT_DIR = r'C:\Users\tiffany.ona\OneDrive - Allen Institute\Documents\VR foraging\ephys\results\behavior'
REPORT_NAME = 'per_mouse_interactive_report.html'
DEFAULT_MICE = ['879294', '866061', '879295', '878027', '878025', '881001', '881000', '881002', '880998', '882419', '882421']
DEFAULT_STAGES = ['graduation']  # None keeps every stage
DEFAULT_START_DATE = '2020-01-01'  # earlier than any training, so every session is found
RERUN_PORT = 8791

def get_condition_code(text):
    if 'delayed' in text:
        return 'D'
    elif 'single' in text:
        return 'S'
    elif 'no_reward' in text or 'noreward' in text or 'null' in text:
        return 'N'
    elif 'double' in text:
        return 'Do'
    else:
        return text


def is_true(series):
    return series.astype(str).str.lower().isin(['true', '1', '1.0'])


# Every session that was already parsed is kept here, so reruns only load what is new or changed
def cache_path():
    return os.path.join(OUT_DIR, 'evaluate_mouse_cache.pkl')


def read_cache():
    try:
        with open(cache_path(), 'rb') as f:
            return pickle.load(f)
    except Exception:
        return {}


EPHYS_SESSIONS_DIR = r'Z:\scratch\tiffany.ona\ephys\sessions'  # the recordings: one folder <mouse>_<date>_<time> per session, with an ecephys folder inside


def session_flags(session_path, mouse):
    """ecephys: the session was recorded (an ecephys folder in the session, or a recording of this mouse the same local day);
    tailguard: the notes of the session mention the tailguard."""
    session_path = Path(session_path)
    ecephys = False
    try:
        ecephys = any(e.is_dir() and 'ecephys' in e.name.lower() for e in os.scandir(session_path))
        if not ecephys:
            when = pd.to_datetime(session_path.name.split('_', 1)[1], format='%Y-%m-%dT%H%M%SZ', utc=True)
            prefix = f"{mouse}_{when.tz_convert('America/Los_Angeles').strftime('%Y-%m-%d')}"
            ecephys = any(e.is_dir() and e.name.startswith(prefix) and os.path.isdir(os.path.join(e.path, 'ecephys'))
                          for e in os.scandir(EPHYS_SESSIONS_DIR))
    except (OSError, ValueError, IndexError):
        pass
    notes = ''
    try:
        with open(session_path / 'acquisition_vrforaging.json') as f:
            notes = str(json.load(f).get('notes') or '').lower()
    except (OSError, ValueError):
        pass
    return dict(ecephys=ecephys, tailguard='tailguard' in notes or 'tail guard' in notes)


def parse_session(session_path, mouse):
    """Parse one session and return its stage and its OdorSite rows (None for thermistor screenings)."""
    all_epochs, stream_data, data = data_access.load_session(session_path)

    try:
        stage = data['config'].streams.tasklogic_input.data['stage_name']
    except KeyError:
        stage = 'Unknown'
    if stage == 'thermistor screening':
        return stage, None

    sites = all_epochs.loc[all_epochs['label'] == 'OdorSite'].copy()
    sites['mouse'] = mouse
    sites['session'] = session_path.name
    sites['date'] = pd.to_datetime(data['config'].streams.session_input.data['date'])
    sites['stage'] = stage
    # Virtual distance travelled over the whole session (divided by 100 to get meters)
    sites['distance_m'] = (all_epochs['start_position'].iloc[-1] + all_epochs['length'].iloc[-1] - all_epochs['start_position'].iloc[0]) / 100
    sites['wait_to_start'] = data['config'].streams.tasklogic_input.data['task_parameters']['operation_control'].get('wait_to_start_duration', 0) or 0
    sites['rig'] = data['config'].streams.rig_input.data['rig_name']
    sites['patch_label'] = sites['patch_label'].apply(get_condition_code)
    # is_choice marks the sites where the mouse stopped
    sites['is_choice'] = is_true(sites['is_choice'])
    # A session with no is_reward column had no water, so no site was rewarded
    if 'is_reward' in sites.columns:
        sites['is_reward'] = is_true(sites['is_reward'])
    else:
        sites['is_reward'] = False
    return stage, sites


def load_odor_sites(mouse_list, stages_to_keep, start_date, use_cache=True):
    cache = read_cache() if use_cache else {}
    n_new = n_cached = 0
    odor_sites = []
    for mouse in mouse_list:
        for session_path in data_access.find_sessions_relative_to_date(mouse=mouse, date_string=start_date, when='on_or_after'):
            name = session_path.name
            mtime = os.path.getmtime(session_path)
            entry = cache.get(name)

            # Parse a session only if it is not cached, it changed on disk, or its stage was skipped before and is wanted now
            stage_wanted = entry is not None and (stages_to_keep is None or entry['stage'] in stages_to_keep)
            if entry is None or entry['mtime'] != mtime or (stage_wanted and entry['sites'] is None and entry['stage'] != 'thermistor screening'):
                print(name)
                try:
                    stage, sites = parse_session(session_path, mouse)
                except Exception as e:
                    print(f"Error loading {name}: {e}")
                    continue
                if sites is not None and stages_to_keep is not None and stage not in stages_to_keep:
                    sites = None  # keep only the stage for now; it is parsed again if that stage is requested later
                entry = cache[name] = dict(mtime=mtime, stage=stage, sites=sites)
                n_new += 1
            else:
                n_cached += 1

            if entry['sites'] is not None and (stages_to_keep is None or entry['stage'] in stages_to_keep):
                odor_sites.append(entry['sites'].assign(**session_flags(session_path, mouse)))  # not cached: cheap, and the notes can change

    if use_cache and n_new:
        with open(cache_path(), 'wb') as f:
            pickle.dump(cache, f)
    print(f'{n_new} sessions parsed, {n_cached} taken from the cache')

    odor_sites = pd.concat(odor_sites, ignore_index=True).sort_values('date')
    odor_sites['session_n'] = odor_sites.groupby('mouse')['date'].rank(method='dense').astype(int) - 1
    return odor_sites


def engaged_time(odor_sites, n_skips=10):
    """Minutes from the first patch until the mouse first skips n_skips patches in a row (a patch is skipped when it has no stop).
    Sessions where that never happens count as engaged for the whole session (disengaged = False)."""
    rows = []
    for session, d in odor_sites.groupby('session'):
        patches = d.groupby('patch_number').agg(onset=('patch_onset', 'min'), stopped=('is_choice', 'any')).sort_index()
        skipped = (~patches['stopped']).astype(int)
        run = skipped.groupby((skipped == 0).cumsum()).cumsum()  # skipped patches in a row so far
        reached = run[run >= n_skips]
        if reached.empty:
            end, disengaged = patches['onset'].max(), False
        else:
            # time at which the first of those n_skips patches started
            end, disengaged = patches['onset'].iloc[patches.index.get_loc(reached.index[0]) - n_skips + 1], True
        rows.append(dict(session=session, engaged_min=(end - patches['onset'].min()) / 60, disengaged=disengaged))
    return pd.DataFrame(rows)


def summarize_sessions(odor_sites):
    if 'ecephys' not in odor_sites:  # sites loaded without the flags
        odor_sites = odor_sites.assign(ecephys=False, tailguard=False)
    # A rewarded stop is a stop (is_choice) where the mouse got water
    odor_sites = odor_sites.assign(rewarded_stop=odor_sites['is_choice'] & odor_sites['is_reward'])
    all_patch_summary = (
        odor_sites
        .groupby(['mouse', 'session_n', 'date', 'stage', 'rig', 'session', 'wait_to_start', 'distance_m', 'patch_number', 'patch_label'])
        .agg(stops=('is_choice', 'sum'),
             sites=('site_number', 'size'),
             rewards=('is_reward', 'sum'),
             rewarded_stops=('rewarded_stop', 'sum'),
             water=('reward_amount', 'sum'))
        .reset_index()
    )
    all_patch_summary['stopped'] = all_patch_summary['stops'] > 0
    # Reward probability at the last stop of each patch (the stop before the mouse left)
    last_stop = (odor_sites[odor_sites['is_choice']].sort_values('site_number')
                 .groupby(['session', 'patch_number'])['reward_probability'].last().rename('p_leaving').reset_index())
    all_patch_summary = all_patch_summary.merge(last_stop, on=['session', 'patch_number'], how='left')
    all_patch_summary['rewards_if_stopped'] = all_patch_summary['rewards'].where(all_patch_summary['stopped'])

    all_session_summary = (
        all_patch_summary
        .groupby(['mouse', 'session_n', 'date', 'stage', 'rig', 'session', 'wait_to_start', 'distance_m'])
        .agg(patches_visited=('stopped', 'sum'),  # only patches with at least one stop
             patches_total=('patch_number', 'nunique'),
             stops=('stops', 'sum'),
             stops_per_patch=('stops', 'mean'),
             fraction_patches_stopped=('stopped', 'mean'),
             sites_per_patch=('sites', 'mean'),
             stops_per_stopped_patch=('stops', lambda x: x[x > 0].mean()),
             rewards=('rewards', 'sum'),
             rewards_per_patch=('rewards', 'mean'),
             water=('water', 'sum'))
        .reset_index()
    )
    all_session_summary = all_session_summary.merge(engaged_time(odor_sites), on='session', how='left')
    all_session_summary['distance_per_reward'] = all_session_summary['distance_m'] / all_session_summary['rewards'].replace(0, np.nan)
    all_session_summary['rewards_per_stop'] = all_session_summary['rewards'] / all_session_summary['stops'].replace(0, np.nan)

    # Per patch type (S, D, N...), for the metrics that are "per patch"
    all_patch_type_summary = (
        all_patch_summary
        .groupby(['mouse', 'session_n', 'stage', 'rig', 'wait_to_start', 'patch_label'])
        .agg(stops_per_patch=('stops', 'mean'),
             rewarded_stops_total=('rewarded_stops', 'sum'),
             stops_total=('stops', 'sum'),
             fraction_patches_stopped=('stopped', 'mean'),
             sites_per_patch=('sites', 'mean'),
             p_leaving=('p_leaving', 'mean'),
             n_patches=('stopped', 'size'),  # total patches of this type
             n_stopped=('stopped', 'sum'),  # patches with stops: the sample size behind the per-stopped-patch metrics
             stops_per_stopped_patch=('stops', lambda x: x[x > 0].mean()),
             rewards_per_patch=('rewards', 'mean'),
             rewards_per_stopped_patch=('rewards_if_stopped', 'mean'))
        .reset_index()
    )
    # Share of all the stops of a patch type that were rewarded
    all_patch_type_summary['pct_rewarded_stops'] = 100 * all_patch_type_summary['rewarded_stops_total'] / all_patch_type_summary['stops_total'].replace(0, np.nan)
    # Marker of every session: square if recorded (ecephys), triangle if the notes say tailguard
    flags = odor_sites[['mouse', 'session_n', 'session', 'ecephys', 'tailguard']].drop_duplicates(['mouse', 'session_n'])
    all_session_summary = all_session_summary.merge(flags[['mouse', 'session', 'ecephys', 'tailguard']], on=['mouse', 'session'], how='left')
    all_patch_type_summary = all_patch_type_summary.merge(flags[['mouse', 'session_n', 'ecephys', 'tailguard']], on=['mouse', 'session_n'], how='left')
    return all_patch_summary, all_session_summary, all_patch_type_summary


metrics_left = {  # one value per session
    'patches_visited': 'Patches\nwith stops',
    'stops': 'Total stops',
    'rewards': 'Rewards\ncollected',
    'distance_m': 'Distance\ntravelled (m)',
    'engaged_min': 'Time engaged (min)',
}
metrics_right = {  # per patch: one line per patch type
    'pct_rewarded_stops': '% of stops\nrewarded',
    'n_stopped': 'Patches visited\nper patch type',
    'p_leaving': 'P(reward)\nat leaving',
    'stops_per_stopped_patch': 'Stops per\npatch visited',
    'rewards_per_stopped_patch': 'Rewards per\nstopped patch',
}
per_patch_type = list(metrics_right)
# Metrics drawn as dots whose size follows a sample size: the column that holds that sample size
size_names = {'stops_total': 'Stops', 'n_stopped': 'Patches visited', 'n_patches': 'Patches'}  # what the dot size counts, for the hover
sized_metrics = {
    'pct_rewarded_stops': 'stops_total',
    'n_stopped': 'stops_total',
    'p_leaving': 'stops_total',
    'stops_per_stopped_patch': 'n_stopped',
    'rewards_per_stopped_patch': 'n_stopped',
}


# Button of the saved pages: asks the report server to load whatever sessions are missing and rewrite the page
RERUN_JS_TEMPLATE = """
var RERUN_URL = (location.protocol.indexOf('http') === 0 ? '' : 'http://127.0.0.1:__PORT__') + '/rerun';
var rerunButton = document.createElement('button');
rerunButton.textContent = 'Rerun';
rerunButton.style.cssText = 'margin-left:16px;padding:2px 14px';
var rerunStatus = document.createElement('span');
rerunStatus.style.marginLeft = '8px';
rerunStatus.textContent = 'Updated __BUILT__';
rerunButton.onclick = function () {
    rerunStatus.textContent = 'loading any missing sessions...';
    rerunButton.disabled = true;
    fetch(RERUN_URL, {method: 'POST'})
        .then(function (r) { if (!r.ok) { throw new Error('rerun failed'); } location.reload(); })
        .catch(function () {
            rerunStatus.textContent = 'Rerun needs the report server to be running (python -m aind_vr_foraging_analysis.utils.reports.per_mouse_report).';
            rerunButton.disabled = false;
        });
};
box.appendChild(rerunButton);
box.appendChild(rerunStatus);
"""


def rerun_js():
    return RERUN_JS_TEMPLATE.replace('__PORT__', str(RERUN_PORT)).replace('__BUILT__', datetime.now().strftime('%Y-%m-%d %H:%M'))


def build_per_mouse_report(session_df, patch_type_df, path=None, width=2500, row_height=230):
    """Interactive version of the per-mouse figure: all panels together, a dropdown picks the mouse."""
    import json
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plotly.colors import qualitative

    missing = [c for c in ('rig', 'wait_to_start') if c not in patch_type_df]  # summary made before these columns were added
    if missing:
        patch_type_df = patch_type_df.merge(session_df[['mouse', 'session_n'] + missing].drop_duplicates(), on=['mouse', 'session_n'], how='left')
    n_rows = len(metrics_left)
    mice = list(session_df['mouse'].unique())
    clean = lambda label: ' '.join(label.split())
    axis = lambda row, col: '' if (row - 1) * 3 + col == 1 else str((row - 1) * 3 + col)

    from itertools import cycle  # cycle so there are enough colors for any number of rigs
    rig_colors = dict(zip(pd.unique(session_df['rig']), cycle(qualitative.D3)))
    all_stages = list(pd.unique(session_df['stage']))
    stage_colors = dict(zip(all_stages, cycle(qualitative.Pastel)))
    # Same patch colors as the matplotlib figure
    base_colors = {'S': color1, 'D': color2, 'N': color3, 'odor_90': color1, 'odor_60': color2, 'odor_0': color3}
    extra = iter(qualitative.Plotly)
    patch_colors = {}
    for label in sorted(patch_type_df['patch_label'].unique()):
        patch_colors[label] = base_colors.get(label) or next(extra)

    fig = make_subplots(
        rows=n_rows + 1, cols=3, shared_xaxes=True, vertical_spacing=0.025, horizontal_spacing=0.05,
        row_heights=[0.25] + [1] * n_rows, column_widths=[0.4, 0.4, 0.2],
        column_titles=['Per session', 'Per patch (one line per patch type)', 'Patch types compared (one line per session)'],
    )
    trace_mouse = []
    shapes_by_mouse = {}
    trace_flag_symbols = {}  # trace index -> marker symbol of each point (circle, square if ecephys, triangle if tailguard)
    patch_types = sorted(patch_type_df['patch_label'].unique())  # x positions of the third column
    rng = np.random.default_rng(0)  # jitter of the dots in the third column
    wait_options = ['All'] + [str(w) for w in sorted(session_df['wait_to_start'].unique())]  # filters of the third column
    rig_options = ['All'] + list(pd.unique(session_df['rig']))
    # Each mouse gets its own line style and marker, so they can be told apart when several are shown
    line_dashes = ['solid', 'dot', 'dashdot', 'longdashdot']
    marker_symbols = ['circle', 'square', 'diamond', 'triangle-up']
    mouse_style = {m: (line_dashes[i % 4], marker_symbols[i % 4]) for i, m in enumerate(mice)}
    for mouse in mice:
        s = session_df.loc[session_df['mouse'] == mouse].sort_values('session_n')
        pt = patch_type_df.loc[patch_type_df['mouse'] == mouse]
        waits = sorted(s.loc[s['wait_to_start'] > 0, 'wait_to_start'].unique())
        wait_alpha = dict(zip(waits, np.linspace(0.25, 0.8, len(waits))))
        shapes = []
        legend_done = set()

        for col_i, metrics in enumerate([metrics_left, metrics_right], start=1):
            # One square per session, colored by rig
            fig.add_trace(go.Scatter(
                x=s['session_n'], y=[0] * len(s), mode='markers', showlegend=False, text=s['rig'],
                marker=dict(symbol='square', size=10, color=[rig_colors[r] for r in s['rig']]),
                hovertemplate='Session %{x}<br>Rig %{text}<extra></extra>',
            ), row=1, col=col_i)
            trace_mouse.append(mouse)

            for row_i, (col, label) in enumerate(metrics.items(), start=2):
                ax = axis(row_i, col_i)
                # Stage bands and wait-time shading
                for stage, grp in s.groupby('stage', sort=False):
                    shapes.append(dict(type='rect', xref='x' + ax, yref='y' + ax + ' domain', layer='below', line_width=0,
                                       x0=grp['session_n'].min() - 0.5, x1=grp['session_n'].max() + 0.5, y0=0, y1=1,
                                       fillcolor=stage_colors[stage], opacity=0.45))
                for n, w in s.loc[s['wait_to_start'] > 0, ['session_n', 'wait_to_start']].itertuples(index=False):
                    shapes.append(dict(type='rect', xref='x' + ax, yref='y' + ax + ' domain', layer='below', line_width=0,
                                       x0=n - 0.5, x1=n + 0.5, y0=0, y1=1, fillcolor='gray', opacity=float(wait_alpha[w])))

                lines = [(None, s)]
                if col in per_patch_type:
                    lines = [(label_, d.sort_values('session_n')) for label_, d in pt.groupby('patch_label')]
                for patch_type, d in lines:
                    sized = col in sized_metrics and patch_type is not None
                    # circles; squares: recorded sessions (ecephys); triangles: tailguard in the notes (squares win if both)
                    is_ephys = d['ecephys'].fillna(False).astype(bool) if 'ecephys' in d else pd.Series(False, index=d.index)
                    is_tail = d['tailguard'].fillna(False).astype(bool) if 'tailguard' in d else pd.Series(False, index=d.index)
                    flag_symbols = np.where(is_ephys, 'square', np.where(is_tail, 'triangle-up', 'circle')).tolist()
                    marker = dict(symbol=flag_symbols)
                    if sized:
                        n_col = sized_metrics[col]
                        marker['size'] = (5 + 20 * d[n_col] / patch_type_df[n_col].max()).tolist()
                    color = patch_colors[patch_type] if patch_type is not None else 'black'
                    fig.add_trace(go.Scatter(
                        x=d['session_n'], y=d[col], mode='lines+markers',
                        line=dict(color=color, dash=mouse_style[mouse][0], width=1), marker=marker,
                        name=f'{patch_type} - {mouse}', legendgroup=f'{patch_type} - {mouse}',
                        customdata=np.stack([d['stage'], d[sized_metrics[col]] if sized else d['stage']], axis=-1),
                        showlegend=patch_type is not None and patch_type not in legend_done,
                        hovertemplate=f'Mouse {mouse}<br>{clean(label)}<br>Session %{{x}}<br>Stage %{{customdata[0]}}<br>%{{y:.2f}}' + (f'<br>{size_names[sized_metrics[col]]}: %{{customdata[1]}}' if sized else '') + f'<extra>{patch_type or ""}</extra>',
                    ), row=row_i, col=col_i)
                    trace_mouse.append(mouse)
                    trace_flag_symbols[len(trace_mouse) - 1] = flag_symbols  # symbols of the points of this trace, by trace index
                    if patch_type is not None:
                        legend_done.add(patch_type)
                    # Dashed stage average
                    for stage, grp in d.groupby('stage', sort=False):
                        if grp[col].notna().any():
                            shapes.append(dict(type='line', xref='x' + ax, yref='y' + ax, line=dict(color=color, width=3, dash='dash'),
                                               x0=grp['session_n'].min() - 0.5, x1=grp['session_n'].max() + 0.5,
                                               y0=grp[col].mean(), y1=grp[col].mean()))
        # Third column: each session is a dot per patch type, joined by a line between patch types.
        # The records are kept in the dots trace (meta) so the page can filter them by wait time and rig.
        for row_i, (col, label) in enumerate(metrics_right.items(), start=2):
            n_col = sized_metrics.get(col)
            records = []  # [session, x (jittered), y, size, color, stage, n, wait, rig, patch type position]
            for n, d in pt.groupby('session_n'):
                d = d.dropna(subset=[col]).set_index('patch_label').reindex(patch_types).dropna(subset=[col])
                for label_, r in d.iterrows():
                    p = patch_types.index(label_)
                    size = 5 + 20 * r[n_col] / patch_type_df[n_col].max() if n_col else 8
                    records.append([int(n), p + rng.uniform(-0.15, 0.15), float(r[col]), float(size), patch_colors[label_], r['stage'],
                                    float(r[n_col]) if n_col else None, str(r['wait_to_start']), r['rig'], p])
            line_x, line_y, sums = [], [], {}
            for k, r in enumerate(records):
                if k and r[0] != records[k - 1][0]:
                    line_x.append(None); line_y.append(None)
                line_x.append(r[1]); line_y.append(r[2])
                sums.setdefault(r[9], []).append(r[2])
            fig.add_trace(go.Scatter(x=line_x, y=line_y, mode='lines', line=dict(color='gray', width=1), opacity=0.5,
                                     showlegend=False, hoverinfo='skip', name='pairs-lines'), row=row_i, col=3)
            trace_mouse.append(mouse)
            fig.add_trace(go.Scatter(
                x=[r[1] for r in records], y=[r[2] for r in records], mode='markers', showlegend=False, name='pairs-dots', meta=records,
                customdata=[[r[0], r[5]] for r in records],
                marker=dict(color=[r[4] for r in records], size=[r[3] for r in records], line=dict(color='black', width=0.5)),
                hovertemplate=f'Mouse {mouse}<br>{clean(label)}<br>Session %{{customdata[0]}}<br>Stage %{{customdata[1]}}<br>%{{y:.2f}}<extra></extra>',
            ), row=row_i, col=3)
            trace_mouse.append(mouse)
            # Mean over the sessions that are shown
            fig.add_trace(go.Scatter(
                x=sorted(sums), y=[np.mean(sums[p]) for p in sorted(sums)], mode='lines+markers', name='pairs-avg', showlegend=False,
                line=dict(color='black', width=3), marker=dict(symbol='diamond', size=14, color='white', line=dict(color='black', width=2)),
                hovertemplate=f'Mouse {mouse}<br>{clean(label)}<br>Mean<br>%{{y:.2f}}<extra></extra>',
            ), row=row_i, col=3)
            trace_mouse.append(mouse)
        fig.update_yaxes(visible=False, row=1, col=3)
        rig_change = s.loc[(s['rig'] != s['rig'].shift()) & s['rig'].shift().notna(), ['session_n', 'rig']]
        for n, rig in rig_change.itertuples(index=False):
            for row_i in range(1, n_rows + 2):
                for col_i in (1, 2):
                    ax = axis(row_i, col_i)
                    shapes.append(dict(type='line', xref='x' + ax, yref='y' + ax + ' domain', x0=n - 0.5, x1=n - 0.5, y0=0, y1=1,
                                       line=dict(color=rig_colors[rig], width=2, dash='dash')))
        shapes_by_mouse[mouse] = shapes

    for col_i, metrics in enumerate([metrics_left, metrics_right], start=1):
        for row_i, label in enumerate(metrics.values(), start=2):
            fig.update_yaxes(title_text=clean(label), row=row_i, col=col_i)
        fig.update_xaxes(title_text='Session number', row=n_rows + 1, col=col_i)
    fig.update_yaxes(visible=False, row=1)
    fig.update_xaxes(visible=False, row=1, col=3)
    fig.update_xaxes(tickmode='array', tickvals=list(range(len(patch_types))), ticktext=patch_types,
                     range=[-0.5, len(patch_types) - 0.5], col=3)
    for row_i, label in enumerate(metrics_right.values(), start=2):
        fig.update_yaxes(title_text=clean(label), row=row_i, col=3)
    fig.update_xaxes(title_text='Patch type', row=n_rows + 1, col=3)

    # Kind of each third-column trace (None for every other trace); the page recomputes them when its filters change
    trace_kind = [t.name if (t.name or '').startswith('pairs-') else None for t in fig.data]
    # Marker symbol of each per-mouse line trace: circle for all when a single mouse is shown, its own symbol when several are
    trace_symbol = [mouse_style[m][1] if i in trace_flag_symbols else None for i, m in enumerate(trace_mouse)]
    flag_symbol_list = [trace_flag_symbols.get(i) for i in range(len(fig.data))]  # per point: circle, square (ecephys) or triangle (tailguard)
    buttons = [
        dict(label=mouse, method='update',
             args=[{'visible': [m == mouse for m in trace_mouse]},
                   {'shapes': shapes_by_mouse[mouse], 'title.text': f'Mouse {mouse}'}])
        for mouse in mice
    ]
    for trace, mouse in zip(fig.data, trace_mouse):
        trace.visible = mouse == mice[0]
    fig.update_layout(
        template='simple_white', height=row_height * (n_rows + 1), width=width, margin=dict(t=150),
        title=dict(text=f'Mouse {mice[0]}', x=0.5, xanchor='center', y=0.98),
        shapes=shapes_by_mouse[mice[0]], legend_title='Patch type',
        updatemenus=[dict(buttons=buttons, x=0, y=1.0 + 60 / (row_height * (n_rows + 1)), xanchor='left', yanchor='bottom', direction='down')],
    )
    if path is not None:
        # In the saved page the dropdown is replaced by checkboxes, so several mice can be shown together.
        # Stage bands, wait shading and dashed averages follow the first checked mouse.
        page_fig = go.Figure(fig)
        page_fig.layout.updatemenus = ()  # update_layout(updatemenus=[]) would keep the old dropdown
        post_script = '''
var gd = document.getElementById('{plot_id}');
var traceMouse = __TRACE_MOUSE__, shapes = __SHAPES__, mice = __MICE__;
var traceSymbol = __TRACE_SYMBOL__, flagSymbols = __FLAG_SYMBOLS__, P60 = __P60__, P90 = __P90__, traceKind = __TRACE_KIND__, waits = __WAITS__, rigs = __RIGS__, paired = __PAIRED__, traceX = __TRACE_X__, dateMap = __DATES__, xAxes = __XAXES__, lastAxes = __LAST_AXES__;
var HALF_DAY = 43200000;
function dayMs(m, k) { return Date.parse(dateMap[m][k]); }
// session number -> date (positions between sessions go halfway between their dates)
function toDate(m, x) {
    var last = Object.keys(dateMap[m]).length - 1, lo = Math.floor(x), hi = Math.ceil(x);
    if (lo < 0) { return new Date(dayMs(m, 0) - HALF_DAY).toISOString(); }
    if (hi > last) { return new Date(dayMs(m, last) + HALF_DAY).toISOString(); }
    return new Date((dayMs(m, lo) + dayMs(m, hi)) / 2).toISOString();
}
var box = document.createElement('div');
box.style.cssText = 'padding:8px;font-family:sans-serif';
box.innerHTML = '<b>Mice shown: </b>';
var xSelect = document.createElement('select');
xSelect.innerHTML = '<option value="session">Session number</option><option value="date">Actual date</option>';
var waitSelect = document.createElement('select');
waits.forEach(function (w) { var o = document.createElement('option'); o.value = w; o.textContent = w; waitSelect.appendChild(o); });
var rigSelect = document.createElement('select');
rigs.forEach(function (r) { var o = document.createElement('option'); o.value = r; o.textContent = r; rigSelect.appendChild(o); });
var meanCheck = document.createElement('input');
meanCheck.type = 'checkbox'; meanCheck.checked = true; meanCheck.onchange = function () { update(); };
// Paired t-test (two-sided) written out so the page needs no stats library
function lgamma(x) {
    var c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
    var y = x, t = x + 5.5, s = 1.000000000190015;
    t -= (x + 0.5) * Math.log(t);
    for (var j = 0; j < 6; j++) { y += 1; s += c[j] / y; }
    return -t + Math.log(2.5066282746310005 * s / x);
}
function betacf(a, b, x) {
    var qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
    if (Math.abs(d) < 1e-30) { d = 1e-30; }
    d = 1 / d;
    var h = d;
    for (var m = 1; m <= 200; m++) {
        var m2 = 2 * m, aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1 + aa * d; if (Math.abs(d) < 1e-30) { d = 1e-30; }
        c = 1 + aa / c; if (Math.abs(c) < 1e-30) { c = 1e-30; }
        d = 1 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1 + aa * d; if (Math.abs(d) < 1e-30) { d = 1e-30; }
        c = 1 + aa / c; if (Math.abs(c) < 1e-30) { c = 1e-30; }
        d = 1 / d;
        var del = d * c; h *= del;
        if (Math.abs(del - 1) < 3e-12) { break; }
    }
    return h;
}
function ibeta(x, a, b) {
    if (x <= 0) { return 0; }
    if (x >= 1) { return 1; }
    var bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    if (x < (a + 1) / (a + b + 2)) { return bt * betacf(a, b, x) / a; }
    return 1 - bt * betacf(b, a, 1 - x) / b;
}
function pairedT(pairs) {
    var d = [];
    Object.keys(pairs).forEach(function (k) { if (pairs[k].a !== undefined && pairs[k].b !== undefined) { d.push(pairs[k].a - pairs[k].b); } });
    var n = d.length;
    if (n < 3) { return 'paired t-test 60 vs 90: n=' + n + ' (too few)'; }
    var mean = d.reduce(function (a, b) { return a + b; }, 0) / n;
    var sd = Math.sqrt(d.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / (n - 1));
    if (sd === 0) { return 'paired t-test 60 vs 90: no variance (n=' + n + ')'; }
    var t = mean / (sd / Math.sqrt(n)), df = n - 1;
    var p = ibeta(df / (df + t * t), df / 2, 0.5);
    var stars = p < 0.001 ? '***' : p < 0.01 ? '**' : p < 0.05 ? '*' : 'n.s.';
    return 'paired t-test 60 vs 90: p=' + (p < 0.001 ? '<0.001' : p.toFixed(3)) + ' ' + stars + ' (n=' + n + ')';
}
// Third column: rebuild dots, lines and mean from the sessions that pass the wait time and rig filters
function refreshPaired(sel) {
    var w = waitSelect.value, g = rigSelect.value;
    var ids = [], X = [], Y = [], dotIds = [], sizes = [], colors = [], custom = [], tests = {};
    traceKind.forEach(function (k, i) {
        if (k != 'pairs-dots' || sel.indexOf(traceMouse[i]) < 0) { return; }
        var recs = gd.data[i].meta.filter(function (r) { return (w == 'All' || r[7] == w) && (g == 'All' || r[8] == g); });
        var key = gd.data[i].xaxis + '|' + gd.data[i].yaxis;
        tests[key] = tests[key] || {};
        recs.forEach(function (r) {  // pairs of (60, 90) values of the same session
            if (r[9] !== P60 && r[9] !== P90) { return; }
            var pk = traceMouse[i] + '|' + r[0];
            tests[key][pk] = tests[key][pk] || {};
            tests[key][pk][r[9] === P60 ? 'a' : 'b'] = r[2];
        });
        var lx = [], ly = [], sums = {}, cnt = {};
        recs.forEach(function (r, n) {
            if (n && r[0] !== recs[n - 1][0]) { lx.push(null); ly.push(null); }
            lx.push(r[1]); ly.push(r[2]);
            sums[r[9]] = (sums[r[9]] || 0) + r[2]; cnt[r[9]] = (cnt[r[9]] || 0) + 1;
        });
        var pos = Object.keys(sums).map(Number).sort(function (a, b) { return a - b; });
        ids.push(i - 1, i, i + 1);
        X.push(lx, recs.map(function (r) { return r[1]; }), pos);
        Y.push(ly, recs.map(function (r) { return r[2]; }), pos.map(function (p) { return sums[p] / cnt[p]; }));
        dotIds.push(i);
        sizes.push(recs.map(function (r) { return r[3]; }));
        colors.push(recs.map(function (r) { return r[4]; }));
        custom.push(recs.map(function (r) { return [r[0], r[5]]; }));
    });
    if (ids.length) {
        Plotly.restyle(gd, {x: X, y: Y}, ids);
        Plotly.restyle(gd, {'marker.size': sizes, 'marker.color': colors, customdata: custom}, dotIds);
    }
    // One test per panel (sessions of all the shown mice pooled), written at the top of the panel
    var notes = (gd.layout.annotations || []).filter(function (a) { return a.name != 'ttest'; });
    if (P60 !== null && P90 !== null) {
        Object.keys(tests).forEach(function (key) {
            var ax = key.split('|');
            notes.push({name: 'ttest', text: pairedT(tests[key]), showarrow: false, xref: ax[0] + ' domain', yref: ax[1] + ' domain',
                        x: 0.5, y: 1, xanchor: 'center', yanchor: 'top', font: {size: 11}});
        });
    }
    Plotly.relayout(gd, {annotations: notes});
}
function update() {
    var sel = [];
    box.querySelectorAll('input[data-mouse]').forEach(function (c) { if (c.checked) sel.push(c.value); });
    var visible = traceMouse.map(function (m, i) { return sel.indexOf(m) >= 0 && (traceKind[i] != 'pairs-avg' || meanCheck.checked); });
    var useDate = xSelect.value == 'date';
    var xs = traceX.map(function (x, i) { return (useDate && !paired[i]) ? x.map(function (n) { return toDate(traceMouse[i], n); }) : x; });
    var shp = sel.length ? JSON.parse(JSON.stringify(shapes[sel[0]])) : [];
    if (useDate && sel.length) { shp.forEach(function (s) { s.x0 = toDate(sel[0], s.x0); s.x1 = toDate(sel[0], s.x1); }); }
    var layout = {shapes: shp, 'title.text': 'Mouse ' + sel.join(', ')};
    xAxes.forEach(function (a) { layout[a + '.type'] = useDate ? 'date' : 'linear'; layout[a + '.autorange'] = true; });
    lastAxes.forEach(function (a) { layout[a + '.title.text'] = useDate ? 'Date' : 'Session number'; });
    Plotly.update(gd, {visible: visible, x: xs}, layout);
    refreshPaired(sel);
    var symIds = [], syms = [];
    traceSymbol.forEach(function (sym, i) {  // one mouse shown: circles, squares (ecephys), triangles (tailguard); several: one symbol per mouse
        if (sym && sel.indexOf(traceMouse[i]) >= 0) { symIds.push(i); syms.push(sel.length == 1 ? flagSymbols[i] : sym); }
    });
    if (symIds.length) { Plotly.restyle(gd, {'marker.symbol': syms}, symIds); }
}
mice.forEach(function (m, i) {
    var label = document.createElement('label');
    label.style.marginRight = '12px';
    var check = document.createElement('input');
    check.type = 'checkbox'; check.dataset.mouse = '1'; check.value = m; check.checked = (i == 0); check.onchange = update;
    label.appendChild(check);
    label.appendChild(document.createTextNode(' ' + m));
    box.appendChild(label);
});
var xLabel = document.createElement('label');
xLabel.style.marginLeft = '16px';
xLabel.appendChild(document.createTextNode('X axis: '));
xSelect.onchange = update;
xLabel.appendChild(xSelect);
box.appendChild(xLabel);
var stageLabel = document.createElement('label');
stageLabel.style.marginLeft = '16px';
stageLabel.appendChild(document.createTextNode('Sessions with wait time (s): '));
waitSelect.onchange = update;
stageLabel.appendChild(waitSelect);
var meanLabel = document.createElement('label');
meanLabel.style.marginLeft = '16px';
meanLabel.appendChild(meanCheck);
meanLabel.appendChild(document.createTextNode(' Show mean'));
box.appendChild(meanLabel);
box.appendChild(stageLabel);
var rigLabel = document.createElement('label');
rigLabel.style.marginLeft = '16px';
rigLabel.appendChild(document.createTextNode('and rig: '));
rigSelect.onchange = update;
rigLabel.appendChild(rigSelect);
box.appendChild(rigLabel);
gd.parentNode.insertBefore(box, gd);
update();
''' + rerun_js()
        paired_axes = {'x' + axis(r, 3) for r in range(1, n_rows + 2)}
        trace_x = [[None if v is None else float(v) if t.xaxis in paired_axes else int(v) for v in t.x] for t in fig.data]
        paired = [t.xaxis in paired_axes for t in fig.data]
        dates = {m: {int(n): d.strftime('%Y-%m-%dT%H:%M:%S') for n, d in
                     pd.to_datetime(session_df.loc[session_df['mouse'] == m].groupby('session_n')['date'].min()).dt.tz_localize(None).items()}
                 for m in mice}
        x_axes = [k for k in page_fig.layout if k.startswith('xaxis') and 'x' + k[5:] not in paired_axes]
        last_axes = ['xaxis' + axis(n_rows + 1, 1), 'xaxis' + axis(n_rows + 1, 2)]
        post_script = (post_script.replace('__PAIRED__', json.dumps(paired)).replace('__TRACE_SYMBOL__', json.dumps(trace_symbol)).replace('__FLAG_SYMBOLS__', json.dumps(flag_symbol_list)).replace('__P60__', json.dumps(patch_types.index('odor_60') if 'odor_60' in patch_types else None)).replace('__P90__', json.dumps(patch_types.index('odor_90') if 'odor_90' in patch_types else None)).replace('__TRACE_KIND__', json.dumps(trace_kind)).replace('__WAITS__', json.dumps(wait_options)).replace('__RIGS__', json.dumps(rig_options)).replace('__TRACE_X__', json.dumps(trace_x)).replace('__DATES__', json.dumps(dates))
                       .replace('__XAXES__', json.dumps(x_axes)).replace('__LAST_AXES__', json.dumps(last_axes))
                       .replace('__TRACE_MOUSE__', json.dumps(trace_mouse))
                       .replace('__SHAPES__', json.dumps(shapes_by_mouse)).replace('__MICE__', json.dumps(mice)))
        page_fig.write_html(path, include_plotlyjs=True, post_script=post_script)
    return fig


def plot_per_mouse_static(session_df, patch_type_df, mouse, figsize=(20, 14), x_axis='session'):
    """The report panels of one mouse as a regular matplotlib figure (for the notebook). Same three columns as the page:
    per session, per patch type, and the patch types compared session by session.
    x_axis is 'session' (session number) or 'date' (the day of each session) for the first two columns."""
    import matplotlib.pyplot as plt

    # Fixed font sizes, so the panels stay readable whatever seaborn context the notebook set (e.g. 'talk')
    sizes = {'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9}
    with plt.rc_context(sizes):
        return _plot_per_mouse_static(session_df, patch_type_df, mouse, figsize, x_axis)


def _plot_per_mouse_static(session_df, patch_type_df, mouse, figsize, x_axis):
    import matplotlib.pyplot as plt

    assert x_axis in ('session', 'date'), "x_axis must be 'session' or 'date'"
    s = session_df[session_df['mouse'] == mouse].sort_values('session_n')
    # Where each session goes on the x axis: its number, or its date
    day = pd.to_datetime(s.drop_duplicates('session_n').set_index('session_n')['date']).dt.tz_localize(None).dt.normalize()
    X = (lambda n: pd.Series(np.asarray(n)).map(day).values) if x_axis == 'date' else (lambda n: np.asarray(n))
    half = pd.Timedelta(hours=12)
    pt = patch_type_df[patch_type_df['mouse'] == mouse]
    patch_types = sorted(patch_type_df['patch_label'].unique())
    base = {'S': color1, 'D': color2, 'N': color3, 'odor_90': color1, 'odor_60': color2, 'odor_0': color3}
    fallback = iter(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    colors = {p: base.get(p) or next(fallback) for p in patch_types}
    rng = np.random.default_rng(0)
    clean = lambda label: ' '.join(label.split())
    size_of = lambda n, n_col: 15 + 160 * n / patch_type_df[n_col].max()

    n_rows = len(metrics_left)
    # A thin top row shows the rig of every session; the metric panels are the rows below it
    all_axes = plt.subplots(n_rows + 1, 3, figsize=figsize, gridspec_kw=dict(
        width_ratios=[1, 1, 0.6], height_ratios=[0.22] + [1] * n_rows, wspace=0.35, hspace=0.45, top=0.88, bottom=0.07, left=0.06, right=0.98))
    fig, top, axes = all_axes[0], all_axes[1][0], all_axes[1][1:]
    for col_i, title in enumerate(['Per session', 'Per patch (one line per patch type)', 'Patch types compared (one line per session)']):
        top[col_i].set_title(title)
    rigs = list(pd.unique(s['rig']))
    rig_colors = dict(zip(rigs, plt.rcParams['axes.prop_cycle'].by_key()['color'] * 3))
    rig_markers = dict(zip(rigs, ['s', 'o', '^', 'D', 'v', 'P', 'X', '*'] * 2))  # one shape per rig, so rigs differ by more than color
    for col_i in (0, 1):
        for r in rigs:  # one small marker per session, so sessions stay separate and rigs can alternate
            d = s[s['rig'] == r]
            top[col_i].scatter(X(d['session_n']), np.zeros(len(d)), marker=rig_markers[r], s=28, color=rig_colors[r], edgecolor='k', linewidth=0.4)
        top[col_i].set_ylabel('Rig', rotation=0, ha='right', va='center')
    top[2].axis('off')  # keeps its title
    for ax in top[:2]:
        ax.set_yticks([])
        ax.set_ylim(-1, 1)
        ax.tick_params(labelbottom=False)
        ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)

    # Wait-time shading (darker for longer waits) and rig changes, on the two session axes
    waits = sorted(s.loc[s['wait_to_start'] > 0, 'wait_to_start'].unique())
    wait_alpha = dict(zip(waits, np.linspace(0.12, 0.4, len(waits))))
    changed = (s['rig'] != s['rig'].shift()) & s['rig'].shift().notna()
    if x_axis == 'date':  # halfway between the last session of one rig and the first of the next
        rig_change = [day[n] - (day[n] - day[p]) / 2 for n, p in zip(s.loc[changed, 'session_n'], s['session_n'].shift()[changed])]
    else:
        rig_change = [n - 0.5 for n in s.loc[changed, 'session_n']]
    for ax in axes[:, :2].ravel():
        for n, w in s.loc[s['wait_to_start'] > 0, ['session_n', 'wait_to_start']].itertuples(index=False):
            (lo, hi) = (day[n] - half, day[n] + half) if x_axis == 'date' else (n - 0.5, n + 0.5)
            ax.axvspan(lo, hi, color='gray', alpha=float(wait_alpha[w]), lw=0)
        for x in rig_change:
            ax.axvline(x, color='tab:red', ls='--', lw=1)

    for row, (col, label) in enumerate(metrics_left.items()):
        ax = axes[row, 0]
        ax.plot(X(s['session_n']), s[col], 'o-', color='black', lw=1, ms=4)
        ax.set_ylabel(clean(label))

    for row, (col, label) in enumerate(metrics_right.items()):
        n_col = sized_metrics.get(col)
        ax, ax3 = axes[row, 1], axes[row, 2]
        for p in patch_types:
            d = pt[pt['patch_label'] == p].sort_values('session_n').dropna(subset=[col])
            ax.plot(X(d['session_n']), d[col], color=colors[p], lw=1, alpha=0.7)
            ax.scatter(X(d['session_n']), d[col], s=size_of(d[n_col], n_col) if n_col else 25, color=colors[p],
                       edgecolor='k', linewidth=0.5, alpha=0.8, label=p if row == 0 else None, zorder=3)
        ax.set_ylabel(clean(label))

        # Third column: a dot per session and patch type, joined between patch types, and the mean of each patch type
        wide = pt.dropna(subset=[col]).pivot(index='session_n', columns='patch_label', values=col).reindex(columns=patch_types)
        sizes = pt.dropna(subset=[col]).pivot(index='session_n', columns='patch_label', values=n_col).reindex(columns=patch_types) if n_col else None
        for n, r in wide.iterrows():
            have = [i for i, p in enumerate(patch_types) if pd.notna(r[p])]
            xs = np.array(have) + rng.uniform(-0.15, 0.15, len(have))
            ax3.plot(xs, [r[patch_types[i]] for i in have], color='gray', lw=1, alpha=0.5)
            ax3.scatter(xs, [r[patch_types[i]] for i in have], color=[colors[patch_types[i]] for i in have], edgecolor='k', linewidth=0.5,
                        s=[size_of(sizes.loc[n, patch_types[i]], n_col) if n_col else 25 for i in have], zorder=3)
        ax3.plot(range(len(patch_types)), wide.mean().values, color='black', lw=3, zorder=4)
        ax3.scatter(range(len(patch_types)), wide.mean().values, marker='D', s=90, color='white', edgecolor='black', linewidth=2, zorder=5)
        ax3.set_xticks(range(len(patch_types)))
        ax3.set_xticklabels(patch_types)
        ax3.set_xlim(-0.5, len(patch_types) - 0.5)
        if 'odor_60' in wide and 'odor_90' in wide:
            pair = wide[['odor_60', 'odor_90']].dropna()
            if len(pair) >= 3:
                from scipy import stats
                p_value = stats.ttest_rel(pair['odor_60'], pair['odor_90']).pvalue
                stars = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'n.s.'
                text = f'paired t-test 60 vs 90: p={"<0.001" if p_value < 0.001 else f"{p_value:.3f}"} {stars} (n={len(pair)})'
            else:
                text = f'paired t-test 60 vs 90: n={len(pair)} (too few)'
        else:
            text = ''
        ax3.set_title(text, fontsize=9)

    for col_i in (0, 1):
        axes[-1, col_i].set_xlabel('Date' if x_axis == 'date' else 'Session number')
        if x_axis == 'date':
            axes[-1, col_i].tick_params(axis='x', labelrotation=45)
        for row in range(n_rows - 1):
            axes[row, col_i].tick_params(labelbottom=False)
    axes[-1, 2].set_xlabel('Patch type')
    for col_i in (0, 1):  # the rig strip lines up with the panels below it
        top[col_i].set_xlim(axes[0, col_i].get_xlim())
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, title='Patch type', loc='upper right', ncol=len(labels), frameon=False, bbox_to_anchor=(0.98, 0.995))
    rig_handles = [plt.Line2D([], [], marker=rig_markers[r], ls='', color=rig_colors[r], markeredgecolor='k', markeredgewidth=0.4) for r in rigs]
    fig.legend(rig_handles, rigs, title='Rig', loc='upper right', ncol=len(rigs), frameon=False, bbox_to_anchor=(0.7, 0.995))
    fig.suptitle(f'Mouse {mouse}', x=0.06, y=0.985, ha='left', fontsize=15)
    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
    return fig


def rerun_data(mouse_list=None, stages_to_keep=DEFAULT_STAGES, start_date=DEFAULT_START_DATE, use_cache=True):
    """Load the sessions (only new or changed ones when cached), summarize them and rewrite the HTML page."""
    mouse_list = mouse_list or DEFAULT_MICE
    odor_sites = load_odor_sites(mouse_list, stages_to_keep, start_date, use_cache)
    all_patch_summary, all_session_summary, all_patch_type_summary = summarize_sessions(odor_sites)
    fig = build_per_mouse_report(all_session_summary, all_patch_type_summary, os.path.join(OUT_DIR, REPORT_NAME))
    return odor_sites, all_patch_summary, all_session_summary, all_patch_type_summary, fig


def serve(host='127.0.0.1', port=RERUN_PORT, mouse_list=None, stages_to_keep=DEFAULT_STAGES, start_date=DEFAULT_START_DATE):
    """Serve the report page; its Rerun button (POST /rerun) loads missing sessions and rebuilds it, with no notebook involved."""
    lock = threading.Lock()  # one rebuild at a time; a click while one runs waits for it
    report_path = os.path.join(OUT_DIR, REPORT_NAME)

    def rebuild():
        with lock:
            rerun_data(mouse_list, stages_to_keep, start_date)

    if not os.path.exists(report_path) or os.path.getmtime(report_path) < os.path.getmtime(__file__):
        print('The page is missing or older than this code: rebuilding it before serving...')
        rebuild()  # so a restart after editing the plots always serves the new version

    class Handler(http.server.BaseHTTPRequestHandler):
        def _reply(self, code, body=b'', content_type='text/plain'):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Access-Control-Allow-Origin', '*')  # lets a page opened from a file use the Rerun button too
            self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._reply(200)

        def do_GET(self):
            if self.path.split('?')[0] not in ('/', '/index.html'):
                return self._reply(404)
            try:
                if not os.path.exists(report_path):
                    rebuild()  # first visit before any report exists
                with open(report_path, 'rb') as f:
                    self._reply(200, f.read(), 'text/html; charset=utf-8')
            except Exception as e:
                self._reply(500, str(e).encode())

        def do_POST(self):
            if self.path != '/rerun':
                return self._reply(404)
            try:
                rebuild()
                self._reply(200, b'ok')
            except Exception as e:
                self._reply(500, str(e).encode())

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer((host, port), Handler)
    print(f'Report server on http://{host}:{port}  (mice: {len(mouse_list or DEFAULT_MICE)}, stages: {stages_to_keep or "all"}). Ctrl+C to stop.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1', help='0.0.0.0 lets other computers open the page')
    parser.add_argument('--port', type=int, default=RERUN_PORT)
    parser.add_argument('--mice', default=','.join(DEFAULT_MICE), help='comma separated mouse ids')
    parser.add_argument('--stages', default=','.join(DEFAULT_STAGES or []), help='comma separated stages, empty for all')
    parser.add_argument('--start-date', default=DEFAULT_START_DATE)
    parser.add_argument('--out-dir', default=OUT_DIR, help='where the page and the session cache are written')
    parser.add_argument('--build-only', action='store_true', help='build the page once and exit instead of serving it')
    args = parser.parse_args()

    OUT_DIR = args.out_dir
    mice = [m.strip() for m in args.mice.split(',') if m.strip()]
    stages = [s.strip() for s in args.stages.split(',') if s.strip()] or None
    if args.build_only:
        rerun_data(mice, stages, args.start_date)
        print(f'Saved {os.path.join(OUT_DIR, REPORT_NAME)}')
    else:
        serve(args.host, args.port, mice, stages, args.start_date)


if __name__ == '__main__':
    main()
