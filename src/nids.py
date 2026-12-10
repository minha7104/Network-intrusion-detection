"""
Shared code for the NSL-KDD intrusion detection study.

Everything that both the training script and the web app need lives here:
column names, the attack-category mapping, data loading and the
preprocessing pipeline. Keeping it in one place means the app always
prepares data exactly the way the model was trained.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_URL = "https://github.com/jmnwong/NSL-KDD-Dataset"  # mirror of the official UNB files

# The 41 traffic features, in the order they appear in the NSL-KDD files
FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["attack", "difficulty"]

CATEGORICAL = ["protocol_type", "service", "flag"]
# counts and byte totals are very skewed, so they get a log(1 + x) transform
SKEWED = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]
DROPPED = ["num_outbound_cmds"]  # always 0 in the training data
OTHER_NUMERIC = [f for f in FEATURES if f not in CATEGORICAL + SKEWED + DROPPED]

# Standard grouping of the attack names into four families
CATEGORY = {
    "normal": "Normal",
    # Denial of Service
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probing / scanning
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Remote to local (unauthorised access from outside)
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # User to root (privilege escalation)
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R", "perl": "U2R",
    "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}
CATEGORY_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load(path):
    """Read one NSL-KDD .txt file and add the label columns."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["category"] = df["attack"].map(CATEGORY)
    if df["category"].isna().any():
        missing = sorted(df.loc[df["category"].isna(), "attack"].unique())
        raise ValueError(f"Unknown attack names: {missing}")
    df["is_attack"] = (df["attack"] != "normal").astype(int)
    return df


def load_all(data_dir="data"):
    d = Path(data_dir)
    return load(d / "KDDTrain+.txt"), load(d / "KDDTest+.txt"), load(d / "KDDTest-21.txt")


def make_preprocessor():
    """One-hot encode the 3 text columns, log-transform skewed counts, scale everything.

    handle_unknown='ignore' matters: the test set contains services the
    training set never saw, and the app may receive them too.
    """
    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("skewed", log_then_scale, SKEWED),
        ("num", StandardScaler(), OTHER_NUMERIC),
    ], remainder="drop")


def check_columns(df):
    """Return the list of required feature columns missing from an uploaded table."""
    return [c for c in FEATURES if c not in df.columns]
