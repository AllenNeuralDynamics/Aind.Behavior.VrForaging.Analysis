"""
Processing of the Batch 8 epochs (no plotting): labels, engagement, blocks and alignment.

``batch8_data`` parses the sessions once and caches the raw epochs; this module turns them into the tables the plotting
notebooks use, so the notebooks only load and plot:
  * ``process_choices``       -> ``summary_df`` of ANALYSIS_summary_mice_choices
  * ``label_sessions``        -> one row per session with the number of reversals and the reversal session of the mouse
  * ``reversal_window``       -> the sessions around the chosen reversal session of every mouse
  * ``summarize_reversal``    -> ``summary_df`` and ``sum_df`` of ANALYSIS_reversal_days
"""
import numpy as np
import pandas as pd


def get_condition_code(text, keep_other: bool = True):
    """Patch type of a patch label: D (delayed), S (single), N (no reward), Do (double). Other labels are kept
    (keep_other=True) or become None."""
    if 'delayed' in text:
        return 'D'
    elif 'single' in text:
        return 'S'
    elif 'no_reward' in text or 'noreward' in text or 'null' in text:
        return 'N'
    elif 'double' in text and keep_other:
        return 'Do'
    return text if keep_other else None


# ------------------------------------------------------------------------------------------------ stages
# The cache keeps every session; the tables below leave out the stages that start with one of these prefixes
EXCLUDED_STAGE_PREFIXES = ('one_odor',)  # one_odor_no_depletion, one_odor_w_depletion_day_0, one_odor_w_depletion_day_1...


def drop_excluded_stages(epochs: pd.DataFrame) -> pd.DataFrame:
    """The epochs without the sessions of the excluded stages (EXCLUDED_STAGE_PREFIXES)."""
    if 'stage' not in epochs.columns or not EXCLUDED_STAGE_PREFIXES:
        return epochs
    return epochs.loc[~epochs['stage'].astype(str).str.startswith(EXCLUDED_STAGE_PREFIXES)]


# ------------------------------------------------------------------------------------------------ engagement
ENGAGEMENT_SKIPPED = 5          # the mouse is disengaged after skipping this many patches in a row
ENGAGEMENT_TYPES = ('S', 'D')   # ...counting only the patches of these types ('S', 'D' or both): the no-reward patches are ignored


def last_engaged_patch(epochs: pd.DataFrame, max_skipped: int = None, types=None):
    """Last patch (patch_number) of the engaged part of one session. A patch is skipped when the mouse made no stop in it; the
    mouse is disengaged from the first patch of the first run of max_skipped skipped patches of the chosen types in a row (a stop in
    a patch of those types ends the run; patches of other types, e.g. no reward, neither count nor break the run).
    Without such a run the whole session is engaged."""
    max_skipped = ENGAGEMENT_SKIPPED if max_skipped is None else max_skipped
    types = ENGAGEMENT_TYPES if types is None else tuple(types)
    sites = epochs.loc[epochs['label'] == 'OdorSite'] if 'label' in epochs.columns else epochs
    patches = sites.groupby('patch_number', sort=True).agg(label=('patch_label', 'first'), stopped=('is_choice', 'max'))
    run = []
    for patch_number, label, stopped in zip(patches.index, patches['label'], patches['stopped']):
        if get_condition_code(str(label)) not in types:
            continue
        if bool(stopped):
            run = []
        else:
            run.append(patch_number)
            if len(run) >= max_skipped:
                return run[0] - 1
    return epochs['patch_number'].max()


# ------------------------------------------------------------------------------------------------ summary of the mice choices
def process_choices(raw_epochs: pd.DataFrame) -> pd.DataFrame:
    """Per-session processing of ANALYSIS_summary_mice_choices: engagement (see last_engaged_patch), odor set of the block and
    patch type, then dates, session numbers and the reversal flag."""
    pieces = []
    raw_epochs = drop_excluded_stages(raw_epochs)
    for _, all_epochs in raw_epochs.groupby('session_folder', sort=False):
        all_epochs = all_epochs.copy()
        all_epochs['session_n'] = 0

        all_epochs['engaged'] = np.where(all_epochs['patch_number'] <= last_engaged_patch(all_epochs), 1, 0)

        try:
            all_epochs['block'] = all_epochs['patch_label'].str.extract(r'set(\d+)').astype(int)
        except ValueError:
            all_epochs['block'] = 0
        all_epochs['patch_label'] = all_epochs['patch_label'].apply(get_condition_code, keep_other=False)
        pieces.append(all_epochs)
    summary_df = pd.concat(pieces[::-1])  # the notebook used to prepend every session

    summary_df['session'] = pd.to_datetime(summary_df['session'])
    # session_n: 0, 1, 2... counting the sessions of each mouse on its own (not the dates of all the mice together)
    order = summary_df[['mouse', 'session', 'session_folder']].drop_duplicates().sort_values(['mouse', 'session', 'session_folder'])
    order['session_n'] = order.groupby('mouse').cumcount()
    summary_df = summary_df.drop(columns='session_n').merge(order, on=['mouse', 'session', 'session_folder'], how='left')
    summary_df.sort_values(by=['mouse', 'session'], inplace=True)
    summary_df['is_reversal'] = summary_df['stage'].str.contains('reversal', case=False, na=False)

    # pre_reversal: the session is before the first session in which the odor set changed (all True for a mouse without reversals)
    changed = summary_df.groupby(['mouse', 'session'])['block'].nunique() > 1
    first_reversal = changed[changed].reset_index().groupby('mouse')['session'].min()
    summary_df['first_reversal_session'] = summary_df['mouse'].map(first_reversal)
    summary_df['pre_reversal'] = summary_df['first_reversal_session'].isna() | (summary_df['session'] < summary_df['first_reversal_session'])
    return summary_df


# ------------------------------------------------------------------------------------------------ reversal sessions
def count_reversals(epochs: pd.DataFrame) -> int:
    """Reversals in one session: how many times the odor set (set<N> in the patch label) changes."""
    blocks = epochs['patch_label'].astype(str).str.extract(r'set(\d+)')[0].dropna().astype(int)
    return int((blocks.diff().abs() > 0).sum())


def label_sessions(all_raw: pd.DataFrame) -> pd.DataFrame:
    """One row per session: n_reversals (reversals in that session) and reversal_session (1, 2, 3... for the sessions of each
    mouse that had a reversal, NaN for the others)."""
    rows = []
    for (mouse, folder), epochs in drop_excluded_stages(all_raw).groupby(['mouse', 'session_folder'], sort=False):
        rows.append(dict(mouse=mouse, session_folder=folder, session=epochs['session'].iloc[0], stage=epochs['stage'].iloc[0],
                         n_reversals=count_reversals(epochs)))
    labels = pd.DataFrame(rows)
    labels['session_date'] = pd.to_datetime(labels['session'])
    labels = labels.sort_values(['mouse', 'session_date', 'session_folder']).reset_index(drop=True)
    had_reversal = labels['n_reversals'] > 0
    labels['reversal_session'] = had_reversal.groupby(labels['mouse']).cumsum().where(had_reversal)
    return labels


def reversal_window(all_raw: pd.DataFrame, session_labels: pd.DataFrame, reversal: int, days: int, days_after: int = None):
    """The epochs from `days` days before to `days_after` days after (default: `days`) the reversal session number `reversal`
    of each mouse, and the date of that session."""
    days_after = days if days_after is None else days_after
    reversal_dates = session_labels.loc[session_labels['reversal_session'] == reversal].set_index('mouse')['session_date']
    days_from_reversal = (pd.to_datetime(all_raw['session']) - all_raw['mouse'].map(reversal_dates)).dt.days
    return all_raw.loc[(days_from_reversal >= -days) & (days_from_reversal <= days_after)], reversal_dates


def reversal_window_sessions(all_raw: pd.DataFrame, session_labels: pd.DataFrame, reversal: int, before: int, after: int):
    """Like reversal_window but counting sessions instead of calendar days: the epochs from `before` sessions before to `after`
    sessions after the reversal session number `reversal` of each mouse (every session of the mouse counts, with or without
    reversal). The epochs get a `session_offset` column (0 = the reversal session, -1 the one before it...). Returns the epochs
    and the date of the reversal session."""
    labels = session_labels.sort_values(['mouse', 'session_date', 'session_folder']).copy()
    labels['session_index'] = labels.groupby('mouse').cumcount()
    reversal_rows = labels.loc[labels['reversal_session'] == reversal].set_index('mouse')
    labels['session_offset'] = labels['session_index'] - labels['mouse'].map(reversal_rows['session_index'])
    window = all_raw.merge(labels[['mouse', 'session_folder', 'session_offset']], on=['mouse', 'session_folder'], how='left')
    window = window.loc[(window['session_offset'] >= -before) & (window['session_offset'] <= after)]
    return window, reversal_rows['session_date']


def align_block_change_after(all_epochs: pd.DataFrame) -> pd.DataFrame:
    """patch_align: patches of each type counted from the start of the block; patch_align_r: counted back from its end (<= 0)."""
    all_epochs = all_epochs.copy()
    for column, step, order in (('patch_align', 1, slice(None)), ('patch_align_r', -1, slice(None, None, -1))):
        block = None
        patch_number = None
        counts = {'N': 0, 'D': 0, 'S': 0}
        for index, row in all_epochs.iloc[order].iterrows():
            if row['block_count'] != block:  # reset at a new block
                block = row['block_count']
                patch_number = None
                counts = {'N': 0, 'D': 0, 'S': 0}
            if row['patch_number'] != patch_number:  # a new patch bumps the counter of its type
                patch_number = row['patch_number']
                if row['patch_label'] in counts:
                    counts[row['patch_label']] += step
            if row['patch_label'] in counts:
                all_epochs.at[index, column] = counts[row['patch_label']]
    return all_epochs


def summarize_reversal(raw_epochs: pd.DataFrame, mouse_list, reversal_dates: pd.Series):
    """Per-session processing of ANALYSIS_reversal_days. Returns (summary_df, sum_df): the epochs with engagement, blocks,
    alignment and reversal_align (days from the reversal session of each mouse), and the fraction of patches visited."""
    sum_pieces, summary_pieces = [], []
    raw_epochs = drop_excluded_stages(raw_epochs)
    for mouse in mouse_list:
        session_n = 0
        for _, all_epochs in raw_epochs.loc[raw_epochs['mouse'] == mouse].groupby('session_folder', sort=False):
            all_epochs = all_epochs.copy()
            all_epochs['session_n'] = session_n
            try:
                all_epochs['block'] = all_epochs['patch_label'].str.extract(r'set(\d+)').astype(int)
            except ValueError:
                all_epochs['block'] = 0

            all_epochs['patch_label'] = all_epochs['patch_label'].apply(get_condition_code)
            all_epochs['patch_number'] += 1

            # Remove segments where the mouse was disengaged
            all_epochs['engaged'] = all_epochs['patch_number'] <= last_engaged_patch(all_epochs)
            all_epochs['block_change'] = np.where(all_epochs['block'].diff().abs() != 0, 1, 0)
            all_epochs['block_count'] = all_epochs['block_change'].cumsum()
            all_epochs = align_block_change_after(all_epochs)

            # Total and visited patches
            patch_total = all_epochs.groupby('patch_label')['patch_number'].nunique()
            visited_filter = (all_epochs.site_number == 0) & (all_epochs.is_choice == 1)
            patch_visited = all_epochs.loc[visited_filter].groupby('patch_label')['patch_number'].nunique()
            patch_df = pd.DataFrame({'patch_number': patch_total, 'visited': patch_visited}).fillna(0)
            patch_df['fraction_visited'] = patch_df['visited'] / patch_df['patch_number']
            patch_df['mouse'] = mouse
            patch_df['session'] = all_epochs['session'].iloc[0]
            patch_df['session_n'] = session_n
            session_n += 1

            sum_pieces.append(patch_df.reset_index())
            summary_pieces.append(all_epochs)

    sum_df = pd.concat(sum_pieces[::-1]) if sum_pieces else pd.DataFrame()
    summary_df = pd.concat(summary_pieces[::-1]) if summary_pieces else pd.DataFrame()
    if len(summary_df):
        session_date = pd.to_datetime(summary_df['session'])
        summary_df['reversal_align'] = (session_date - summary_df['mouse'].map(reversal_dates)).dt.days
    return summary_df, sum_df


# Reward structure of the delayed patch of each mouse: it does not change across sessions
DELAYED_PATCH_TYPE = {
    '863700': 'capped', '863680': 'capped', '849495': 'capped', '846439': 'capped', '866062': 'capped',
    '863704': 'reduced', '846440': 'reduced', '846441': 'reduced', '863696': 'reduced',
    '864848': 'full', '864847': 'full', '863698': 'full', '866064': 'full',
}


# ------------------------------------------------------------------------------------------------ reversal events
def reversal_events(all_raw: pd.DataFrame) -> pd.DataFrame:
    """Every odor that changed patch type at a reversal (odor set change within a session), one row per patch of that odor.

    Columns: mouse, session, session_folder, change (1st, 2nd... reversal of the session), odor_label, from_type, to_type,
    reversal_type (e.g. 'S→D': the odor was a single patch before and is a delayed patch after), patch_rel (-1, -2... the patches of
    that odor before the reversal, 1, 2... after) and stops (stops made in that patch). Only engaged patches."""
    rows = []
    for (mouse, folder), epochs in drop_excluded_stages(all_raw).groupby(['mouse', 'session_folder'], sort=False):
        epochs = epochs.copy()
        epochs['block'] = epochs['patch_label'].astype(str).str.extract(r'set(\d+)')[0].astype(float)
        epochs['type'] = epochs['patch_label'].apply(get_condition_code, keep_other=False)
        epochs = epochs.dropna(subset=['block', 'type'])
        if epochs.empty:
            continue
        epochs = epochs.loc[epochs['patch_number'] <= last_engaged_patch(epochs)]
        patches = (epochs.groupby('patch_number', sort=True)
                   .agg(block=('block', 'first'), type=('type', 'first'), odor=('odor_label', 'first'), stops=('is_choice', 'sum'),
                        session=('session', 'first')).reset_index())
        patches['stops'] = patches['stops'].astype(float)
        # first site of each patch: did the mouse stop, was it rewarded; second site: did it stop (NaN: the patch was left before)
        sites = epochs.loc[epochs['label'] == 'OdorSite']
        first = sites.loc[sites['site_number'] == 0].groupby('patch_number').agg(first_choice=('is_choice', 'first'), first_reward=('is_reward', 'first'))
        second = sites.loc[sites['site_number'] == 1].groupby('patch_number').agg(second_choice=('is_choice', 'first'))
        patches = patches.merge(first, on='patch_number', how='left').merge(second, on='patch_number', how='left')
        stopped_first = patches['first_choice'].astype(float) == 1
        patches['first_outcome'] = np.where(stopped_first, np.where(patches['first_reward'].astype(float) == 1, 'reward', 'failure'), None)
        patches['stopped_site_1'] = patches['second_choice'].astype(float)
        change_points = patches.index[patches['block'].diff().abs() > 0].tolist()
        for number, point in enumerate(change_points, start=1):
            end = change_points[number] if number < len(change_points) else len(patches)
            start = change_points[number - 2] if number > 1 else 0
            before, after = patches.iloc[start:point], patches.iloc[point:end]
            for odor in set(before['odor']) & set(after['odor']):
                odor_before, odor_after = before.loc[before['odor'] == odor], after.loc[after['odor'] == odor]
                from_type, to_type = odor_before['type'].iloc[-1], odor_after['type'].iloc[0]
                if from_type == to_type:
                    continue
                for relative, part in ((-np.arange(len(odor_before), 0, -1), odor_before), (np.arange(1, len(odor_after) + 1), odor_after)):
                    rows.append(pd.DataFrame(dict(mouse=mouse, session=part['session'].iloc[0], session_folder=folder, change=number,
                                                  odor_label=odor, from_type=from_type, to_type=to_type, patch_rel=relative,
                                                  stops=part['stops'].values, first_outcome=part['first_outcome'].values,
                                                  stopped_site_1=part['stopped_site_1'].values)))
    events = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(events):
        events['reversal_type'] = events['from_type'] + '→' + events['to_type']
    return events


def patch_fractions(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Per mouse, session and patch type (engaged patches): patch_number = patches of that type, visited = patches where the mouse
    made the first stop, fraction_visited = visited / patch_number."""
    engaged = summary_df.loc[summary_df['engaged'] == 1]
    keys = ['mouse', 'session', 'session_n', 'patch_label']
    total = engaged.groupby(keys)['patch_number'].nunique()
    visited = engaged.loc[(engaged['site_number'] == 0) & (engaged['is_choice'] == 1)].groupby(keys)['patch_number'].nunique()
    out = pd.DataFrame({'patch_number': total, 'visited': visited}).fillna(0).reset_index()
    out['fraction_visited'] = out['visited'] / out['patch_number']
    return out


def patches_before_first_reversal(all_raw: pd.DataFrame, session_labels: pd.DataFrame, patch_type: str = 'D') -> pd.DataFrame:
    """The engaged patches of one type (default delayed) in the sessions before the first reversal of each mouse (all the sessions of a
    mouse without reversals), with the stops made in each.

    Columns: mouse, session, session_folder, sessions_before (1 = the last session before the first reversal, 2 = the one before...),
    patch_rel (1, 2, 3...: order of the patches of that type in the session), odor_label and stops."""
    labels = session_labels.sort_values(['mouse', 'session_date', 'session_folder']).copy()
    labels['session_index'] = labels.groupby('mouse').cumcount()
    first_reversal = labels.loc[labels['n_reversals'] > 0].groupby('mouse')['session_index'].min()
    labels['first_reversal_index'] = labels['mouse'].map(first_reversal)
    n_sessions = labels.groupby('mouse')['session_index'].transform('max') + 1
    labels['first_reversal_index'] = labels['first_reversal_index'].fillna(n_sessions)  # no reversal: all the sessions count
    pre = labels.loc[labels['session_index'] < labels['first_reversal_index']].copy()
    pre['sessions_before'] = (pre['first_reversal_index'] - pre['session_index']).astype(int)
    rows = []
    for (mouse, folder), epochs in all_raw.merge(pre[['mouse', 'session_folder']], on=['mouse', 'session_folder']).groupby(['mouse', 'session_folder'], sort=False):
        epochs = epochs.copy()
        epochs['type'] = epochs['patch_label'].apply(get_condition_code, keep_other=False)
        epochs = epochs.dropna(subset=['type'])
        epochs = epochs.loc[epochs['patch_number'] <= last_engaged_patch(epochs)]
        patches = (epochs.groupby('patch_number', sort=True)
                   .agg(type=('type', 'first'), odor_label=('odor_label', 'first'), stops=('is_choice', 'sum'), session=('session', 'first')).reset_index())
        patches = patches.loc[patches['type'] == patch_type].copy()
        patches['stops'] = patches['stops'].astype(float)
        patches['patch_rel'] = np.arange(1, len(patches) + 1)
        patches['mouse'], patches['session_folder'] = mouse, folder
        rows.append(patches.drop(columns=['patch_number', 'type']))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out.merge(pre[['mouse', 'session_folder', 'sessions_before']], on=['mouse', 'session_folder'], how='left')
