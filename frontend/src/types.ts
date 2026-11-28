export interface TokenInfo {
  token: string;
  id: number;
}

export interface PredictionInfo {
  class_id: 0 | 1;
  label: "BENIGN" | "MALICIOUS";
  probability: number;
  threshold: number;
}

export interface TraceResult {
  history_id?: number;
  prediction: PredictionInfo;
  latency_ms: number;
  domain_anonymized: boolean;
  formatted_text: string;
  tokens: TokenInfo[];
  max_length: number;
  raw_numerical: Record<string, number>;
  scaled_numerical: Record<string, number>;
}

export interface DnsPayload {
  domain: string | null;
  DNSRecordType: string;
  TLD: string | null;
  CountryCode: string;
  RegisteredCountry: string;
  RegisteredOrg: string;
  ASN: number;
  HttpResponseCode: number;
  CreationDate: number;
  LastUpdateDate: number;
  DomainLength?: number;
  Entropy?: number;
  ConsoantRatio?: number;
  VowelRatio?: number;
  ConsoantSequence?: number;
  VowelSequence?: number;
  DomainInAlexaDB: boolean;
  MXDnsResponse: boolean;
  TXTDnsResponse: boolean;
  HasSPFInfo: boolean;
  HasDkimInfo: boolean;
  HasDmarcInfo: boolean;
  IpReputation: boolean;
  DomainReputation: boolean;
  CommonPorts: boolean;
}

export interface HealthInfo {
  status: string;
  backend: string;
  backbone: string;
  include_identifiers: boolean;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  confusion_matrix: number[][];
  test_samples: number;
}

export interface HistoryItem {
  id: number;
  created_at: string;
  source: string;
  label: "BENIGN" | "MALICIOUS";
  class_id: 0 | 1;
  probability: number;
  latency_ms: number;
  dns_record_type: string;
  tld: string;
  registered_org: string;
  country_code: string;
  formatted_text: string;
  has_trace: number | boolean;
}

export interface HistoryDetail extends HistoryItem {
  trace: TraceResult | null;
}

export interface BatchCsvResponse {
  summary: {
    total: number;
    benign: number;
    malicious: number;
  };
  items: Array<{
    row_index: number;
    history_id: number;
    formatted_text: string;
    latency_ms: number;
    class_id: 0 | 1;
    label: "BENIGN" | "MALICIOUS";
    probability: number;
    threshold: number;
  }>;
}
