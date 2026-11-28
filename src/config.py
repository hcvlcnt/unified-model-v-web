"""Shared configuration, feature schemas, and default hyperparameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "BenignAndMaliciousDataset.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "v1"
DEFAULT_HF_REPO_ID = "cavalcant/unified-dns-classifier"

TARGET_COLUMN = "Class"
ID_TO_LABEL = {0: "BENIGN", 1: "MALICIOUS"}
LABEL_TO_ID = {"BENIGN": 0, "MALICIOUS": 1}

BOOLEAN_NUMERICAL_FEATURES = [
    "IpReputation",
    "DomainReputation",
    "MXDnsResponse",
    "TXTDnsResponse",
    "HasSPFInfo",
    "HasDkimInfo",
    "HasDmarcInfo",
    "DomainInAlexaDB",
    "CommonPorts",
]

NUMERICAL_FEATURES = [
    "ASN",
    "SubdomainNumber",
    "Entropy",
    "EntropyOfSubDomains",
    "StrangeCharacters",
    "ConsoantRatio",
    "NumericRatio",
    "SpecialCharRatio",
    "VowelRatio",
    "ConsoantSequence",
    "VowelSequence",
    "NumericSequence",
    "SpecialCharSequence",
    "DomainLength",
    "IpReputation",
    "DomainReputation",
    "MXDnsResponse",
    "TXTDnsResponse",
    "HasSPFInfo",
    "HasDkimInfo",
    "HasDmarcInfo",
    "DomainInAlexaDB",
    "CommonPorts",
    "CreationDate",
    "LastUpdateDate",
    "HttpResponseCode",
]

# Excludes Domain and Ip by default to preserve anonymity and avoid ID leakage.
TEXT_METADATA_FEATURES = [
    "DNSRecordType",
    "CountryCode",
    "RegisteredCountry",
    "RegisteredOrg",
    "TLD",
]

TEXT_IDENTIFIER_FEATURES = [
    "Domain",
    "Ip",
]

DEFAULT_BACKBONE = "distilbert/distilbert-base-uncased"
DEFAULT_MAX_LENGTH = 48
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 3
DEFAULT_LEARNING_RATE = 3e-5
DEFAULT_TEST_SIZE = 20000
DEFAULT_VAL_FRACTION = 0.1
DEFAULT_RANDOM_SEED = 42
