from __future__ import annotations


def normalize_protein_sequence(seq: str) -> str:
    cleaned = seq.strip().upper()
    return "".join(ch for ch in cleaned if "A" <= ch <= "Z")


def normalize_rna_sequence(seq: str) -> str:
    cleaned = seq.strip().upper().replace("T", "U")
    return "".join(ch for ch in cleaned if ch in {"A", "U", "C", "G"})


def _query_only_msa_dict(sequence: str, tag: str) -> dict:
    # API requires msa / paired_msa to be dictionary objects.
    # Query-only alignment is represented as one record in a synthetic database bucket.
    return {
        "query_only": {
            "a3m": {
                "records": [
                    {
                        "id": tag,
                        "sequence": sequence,
                    }
                ]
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
        "inputs": [
            {
                "input_id": job_name,
                "molecules": [
                    {
                        "type": "protein",
                        "id": "A",
                        "sequence": protein,
                        "msa": _query_only_msa_dict(protein, "protein_query"),
                        "paired_msa": _query_only_msa_dict(protein, "protein_query"),
                    },
                    {
                        "type": "rna",
                        "id": "R",
                        "sequence": rna,
                        "msa": _query_only_msa_dict(rna, "rna_query"),
                    },
                ],
                "diffusion_samples": 1,
                "output_format": "mmcif",
            }
        ]
    }
