from __future__ import annotations


def normalize_protein_sequence(seq: str) -> str:
    cleaned = seq.strip().upper()
    return "".join(ch for ch in cleaned if "A" <= ch <= "Z")


def normalize_rna_sequence(seq: str) -> str:
    cleaned = seq.strip().upper().replace("T", "U")
    return "".join(ch for ch in cleaned if ch in {"A", "U", "C", "G"})


def _query_only_msa_dict(sequence: str) -> dict:
    # OpenFold3 NIM expects MSA as: main_db -> csv -> { alignment, format }.
    # A query-only alignment is a single-row CSV with the query sequence.
    return {
        "main_db": {
            "csv": {
                "alignment": f"key,sequence\n-1,{sequence}",
                "format": "csv",
            }
        }
    }


def build_openfold3_request(
    protein_sequence: str,
    rna_sequence: str,
    job_name: str,
) -> dict:
    protein = normalize_protein_sequence(protein_sequence)
    rna = normalize_rna_sequence(rna_sequence)

    return {
        "request_id": job_name,
        "inputs": [
            {
                "input_id": job_name,
                "molecules": [
                    {
                        "type": "protein",
                        "id": "A",
                        "sequence": protein,
                        "msa": _query_only_msa_dict(protein),
                    },
                    {
                        "type": "rna",
                        "id": "B",
                        "sequence": rna,
                        "msa": _query_only_msa_dict(rna),
                    },
                ],
                "output_format": "pdb",
            }
        ],
    }
