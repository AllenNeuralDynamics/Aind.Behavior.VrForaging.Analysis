from datetime import datetime
import pytz
import os 
from pathlib import Path
from typing import List, Literal

import time

from aind_vr_foraging_analysis.utils.parsing import parse, AddExtraColumns

def parse_user_date(user_date_str):
    """
    Parses a user-provided date string in the format 'YYYY-MM-DD' and returns a datetime.date object.

    Parameters:
    user_date_str (str): A string representing a date in the format 'YYYY-MM-DD'.

    Returns:
    datetime.date: The parsed date if the format is valid.
    None: If the input format is incorrect.
    """
    try:
        return datetime.strptime(user_date_str, "%Y-%m-%d").date()  # Convert user input to date
    except ValueError:
        return "Invalid date format"  # Return None if the format is incorrect

def extract_and_convert_time(filename):
    """
    Extracts a timestamp from a filename and converts it to a local date in the 'America/Los_Angeles' timezone.

    The filename must follow one of these formats:
    - 'prefix_YYYY-MM-DDTHHMMSSZ_suffix' (UTC timestamp, indicated by 'Z')
    - 'prefix_YYYYMMDDTHHMMSS_suffix' (Local time in 'America/Los_Angeles')

    Parameters:
    filename (str): A string containing a timestamp in one of the expected formats.

    Returns:
    datetime.date: The extracted and converted local date.
    str: "Invalid filename format" if the filename format does not match expectations.
    """
    seattle_tz = pytz.timezone('America/Los_Angeles')

    # Extract the timestamp part
    timestamp_part = filename.split("_")[1]

    try:
        if "Z" in timestamp_part:  # Case: UTC timestamp
            dt_utc = datetime.strptime(timestamp_part, "%Y-%m-%dT%H%M%SZ")
            dt_local = dt_utc.replace(tzinfo=pytz.utc).astimezone(seattle_tz)
        else:  # Case: Already local time
            dt_local = datetime.strptime(timestamp_part, "%Y%m%dT%H%M%S")
            dt_local = seattle_tz.localize(dt_local)
        return dt_local.date()
    except ValueError:
        return "Invalid filename format"

from typing import List, Literal, Optional
from pathlib import Path
import os

def find_sessions_relative_to_date(base_paths: List[str] = ['Z:/scratch/vr-foraging/data', 'Z:/stage/vr-foraging/data'], 
                                   mouse: str = '', 
                                   date_string: str = '', 
                                   when: Literal['before', 'after', 'on', 'between', 'on_or_before', 'on_or_after'] = 'on', 
                                   end_date_string: str = None,
                                   flat_base_paths: List[str] = ['Z:/scratch/tiffany.ona/ephys/sessions']):
    """
    Find the sessions of a mouse that fulfill a date condition.

    `base_paths` hold one folder per mouse (base/mouse/session). `flat_base_paths` hold the
    sessions directly (base/<mouse>_<YYYY-MM-DD>_<HH-MM-SS>), as in the ephys sessions folder.
    """

    target_date = parse_user_date(date_string)
    end_date = parse_user_date(end_date_string) if when == 'between' else None

    matching_sessions = []

    def date_matches(session_date):
        if when == 'before':
            return session_date < target_date
        elif when == 'after':
            return session_date > target_date
        elif when == 'on_or_before':
            return session_date <= target_date
        elif when == 'on_or_after':
            return session_date >= target_date
        elif when == 'on':
            return session_date == target_date
        elif when == 'between':
            if end_date is None:
                raise ValueError("end_date_string must be provided when 'when' is 'between'")
            return target_date <= session_date <= end_date
        raise ValueError(f"Invalid 'when' argument: {when}")

    for base_path in base_paths:  # loop through both root folders
        directory = os.path.join(base_path, mouse)

        if not os.path.exists(directory):
            continue

        files = os.listdir(directory)
        sorted_files = sorted(files, key=lambda x: os.path.getctime(os.path.join(directory, x)))
        for file_name in sorted_files:
            try:
                session_date = extract_and_convert_time(file_name)
            except IndexError:  # name has no "_<timestamp>" part
                continue
            if isinstance(session_date, str):  # "Invalid filename format": not a session folder, skip it
                continue
            if date_matches(session_date):
                matching_sessions.append(Path(directory) / file_name)

    for base_path in flat_base_paths:  # folders where the sessions are not grouped by mouse
        if not os.path.exists(base_path):
            continue

        for file_name in sorted(os.listdir(base_path)):
            parts = file_name.split('_')
            if parts[0] != mouse or not (Path(base_path) / file_name).is_dir():
                continue
            try:
                session_date = datetime.strptime(parts[1], "%Y-%m-%d").date()
            except (IndexError, ValueError):
                continue

            if date_matches(session_date):
                matching_sessions.append(Path(base_path) / file_name)

    if not matching_sessions:
        print(f"No sessions found for {mouse} "
            f"with '{when}' on {date_string}"
            f"{' to ' + end_date_string if end_date else ''}")

    return matching_sessions


def load_session(session_path: Path, extra:bool=True):
    """
    Loads and processes a behavioral session from a given path.
    
    Parameters:
    ----------
    session_path : Path
        Full path to the session directory containing the raw data.

    Returns:
    -------
    all_epochs : pd.DataFrame
        A DataFrame of parsed and enriched behavioral epochs from the session.
        
    stream_data : object
        An object containing continuous data streams (e.g., analog signals, encoder).
        
    data : dict or object
        The raw session data as returned by `parse.load_session_data()`.
    """
    
    data = parse.load_session_data(session_path)

    all_epochs = parse.parse_dataframe(data)
    
    if extra:
        extra_columns = AddExtraColumns(all_epochs, run_on_init=True)
        all_epochs = extra_columns.get_all_epochs()

    stream_data = parse.ContinuousData(data)
    
    return all_epochs, stream_data, data
