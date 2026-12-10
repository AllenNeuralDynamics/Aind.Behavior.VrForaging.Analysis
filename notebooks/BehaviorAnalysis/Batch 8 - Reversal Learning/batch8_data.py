"""
Shared data asset for the notebooks of the Batch 8 (reversal learning) folder.

Every session is parsed once (``data_access.load_session``) and stored in a temp folder; the three notebooks
(summary_mice_choices, reversal_days, forced_rewards) load that asset instead of parsing the sessions again.

Per session two files are stored in ``<temp>/vr_foraging_cache/batch8_<CACHE_VERSION>/<mouse>/``:
  * ``<session>.epochs.pkl``: the epochs exactly as returned by ``load_session(extra=True)`` (no notebook-specific
    transformation: raw ``patch_label``, raw ``patch_number``...) plus the session-level columns listed in ``SESSION_COLUMNS``
    and the per-epoch forced-reward columns.
  * ``<session>.meta.pkl``: one small dict per session (stage, trainer, forced rewards...), used for the per-session views.

Bump ``CACHE_VERSION`` after changing how something is computed in this file, or pass ``recompute=True``.
"""
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from aind_vr_foraging_analysis.utils.parsing import data_access

CACHE_VERSION = 'v1'

# Single list of mice for the whole folder (the 12 mice of the batch + 863703 and 866062)
MOUSE_LIST = ['846440', '846441', '846439', '849495', '863680', '863700', '863703', '863704', '863696', '863698',
              '864848', '864847', '866064', '866062']

# The 12 mice of the reversal batch (MOUSE_LIST without 863703 and 866062), used by the summary and reversal-days notebooks
MAIN_MICE = [m for m in MOUSE_LIST if m not in ('863703', '866062')]

# Columns added to every epoch row
SESSION_COLUMNS = ['mouse', 'session', 'session_folder', 'stage', 'trainer', 'rig', 'forced_in_epoch', 'forced_early_in_epoch',
                   'session_forced_rewards', 'session_forced_volume', 'session_rewards_total']


def cache_dir(mouse: str) -> Path:
    path = Path(tempfile.gettempdir()) / 'vr_foraging_cache' / f'batch8_{CACHE_VERSION}' / str(mouse)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _parse_session(session_path: Path, mouse: str):
    """Parse one session: epochs (+ session columns) and the per-session meta dict."""
    epochs, _, data = data_access.load_session(session_path, extra=True)
    epochs = epochs.copy()
    config = data['config'].streams
    software_events = data['software_events'].streams

    config.tasklogic_input.load_from_file()
    stage = config.tasklogic_input.data.get('stage_name', 'Unknown')
    config.session_input.load_from_file()
    trainer = ' + '.join(config.session_input.data.get('experimenter', []))  # who ran the session
    try:
        rig = config.rig_input.data['rig_name']
    except Exception:
        rig = None

    # Forced rewards (ForceGiveReward event, only present in some sessions): count per epoch and on the early sites
    # (first or second site of a delayed patch, or first site of a single patch)
    n_forced, forced_volume = 0, 0.0
    in_epoch = np.zeros(len(epochs), dtype=int)
    early_in_epoch = np.zeros(len(epochs), dtype=int)
    if 'ForceGiveReward' in software_events:
        software_events.ForceGiveReward.load_from_file()
        forced = software_events.ForceGiveReward.data
        n_forced, forced_volume = len(forced), float(forced['data'].sum())
        epoch_t = epochs.index.values
        for t in forced.index.values:
            pos = np.searchsorted(epoch_t, t, side='right') - 1
            if pos < 0:  # before the first epoch: it belongs to no epoch
                continue
            in_epoch[pos] += 1
            epoch = epochs.iloc[pos]
            if epoch['label'] != 'OdorSite':
                continue
            is_delayed, is_single = 'delayed' in str(epoch['patch_label']), 'single' in str(epoch['patch_label'])
            early_in_epoch[pos] += int((is_delayed and epoch['site_number'] <= 1) or (is_single and epoch['site_number'] == 0))
    software_events.GiveReward.load_from_file()
    n_rewards = int((software_events.GiveReward.data['data'] > 0).sum())

    epochs['mouse'] = mouse
    epochs['session'] = session_path.name[7:17]  # YYYY-MM-DD
    epochs['session_folder'] = session_path.name
    epochs['stage'] = stage
    epochs['trainer'] = trainer
    epochs['rig'] = rig
    epochs['forced_in_epoch'] = in_epoch
    epochs['forced_early_in_epoch'] = early_in_epoch
    epochs['session_forced_rewards'] = n_forced
    epochs['session_forced_volume'] = forced_volume
    epochs['session_rewards_total'] = n_rewards

    meta = dict(mouse=mouse, session=session_path.name[7:17], session_folder=session_path.name, session_path=str(session_path),
                stage=stage, trainer=trainer, rig=rig, forced_rewards=n_forced, forced_volume=forced_volume,
                early_forced=int(early_in_epoch.sum()), rewards_total=n_rewards)
    return epochs, meta


def _find_sessions(mouse: str, start: str = '2020-01-01', end: str = None):
    if end is None:
        return data_access.find_sessions_relative_to_date(mouse=mouse, date_string=start, when='on_or_after')
    return data_access.find_sessions_relative_to_date(mouse=mouse, date_string=start, when='between', end_date_string=end)


def build(mice=None, start: str = '2020-01-01', end: str = None, recompute: bool = False, verbose: bool = True):
    """Parse (and cache) the sessions that are not in the temp asset yet. Returns the list of (mouse, session folder name)."""
    done = []
    for mouse in (MOUSE_LIST if mice is None else mice):
        mouse = str(mouse)
        folder = cache_dir(mouse)
        for session_path in _find_sessions(mouse, start, end):
            session_path = Path(session_path)
            epochs_file = folder / f'{session_path.name}.epochs.pkl'
            meta_file = folder / f'{session_path.name}.meta.pkl'
            failed_file = folder / f'{session_path.name}.failed.txt'  # sessions that cannot be parsed are not tried again (recompute=True does)
            if failed_file.exists() and not recompute:
                continue
            if recompute or not (epochs_file.exists() and meta_file.exists()):
                if verbose:
                    print(f'{mouse} {session_path.name}: parsing')
                try:
                    epochs, meta = _parse_session(session_path, mouse)
                except Exception as e:  # a broken session should not stop the other mice
                    print(f'{mouse} {session_path.name}: skipped ({type(e).__name__}: {e})')
                    failed_file.write_text(f'{type(e).__name__}: {e}')
                    continue
                failed_file.unlink(missing_ok=True)
                epochs.to_pickle(epochs_file)
                meta_file.write_bytes(pickle.dumps(meta))
            done.append((mouse, session_path.name))
    return done


def load_sessions(mice=None, start: str = '2020-01-01', end: str = None, recompute: bool = False) -> pd.DataFrame:
    """One row per session (stage, trainer, forced rewards, early forced rewards, total rewards, path...)."""
    rows = []
    for mouse, name in build(mice, start, end, recompute):
        rows.append(pickle.loads((cache_dir(mouse) / f'{name}.meta.pkl').read_bytes()))
    sessions = pd.DataFrame(rows)
    if not sessions.empty:
        sessions['session'] = pd.to_datetime(sessions['session'])
        sessions['early_pct'] = 100 * sessions['early_forced'] / sessions['forced_rewards'].replace(0, np.nan)
    return sessions


def load_epochs(mice=None, start: str = '2020-01-01', end: str = None, recompute: bool = False) -> pd.DataFrame:
    """All the epochs of the sessions in the date range (``session`` is the YYYY-MM-DD string; transform it in the notebook if needed)."""
    frames = [pd.read_pickle(cache_dir(mouse) / f'{name}.epochs.pkl') for mouse, name in build(mice, start, end, recompute)]
    return pd.concat(frames) if frames else pd.DataFrame()
