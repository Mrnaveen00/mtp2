from __future__ import annotations

import json
import time
from urllib import error, request

from config.settings import Settings


def _join_url(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + path.lstrip("/")


def _http_json(method: str, url: str, payload: dict | None, headers: dict[str, str], timeout: int) -> dict:
    body = None
    req_headers = dict(headers)
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = request.Request(url=url, method=method, data=body, headers=req_headers)
    with request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        if not raw.strip():
            return {}
        return json.loads(raw)


def _mock_structure_from_sequences(protein: str, rna: str) -> str:
    lines = [
        "HEADER    MTP2 MOCK STRUCTURE",
        "TITLE     MOCK STRUCTURE WHEN NIM IS NOT CONFIGURED",
    ]

    atom_index = 1
    residue_index = 1
    for aa in protein[:50]:
        lines.append(
            f"ATOM  {atom_index:5d}  CA  {aa:>3} A{residue_index:4d}    0.000   0.000   0.000  1.00 20.00           C"
        )
        atom_index += 1
        residue_index += 1

    residue_index = 1
    for nt in rna[:50]:
        lines.append(
            f"ATOM  {atom_index:5d}  P   {nt:>3} R{residue_index:4d}    1.000   1.000   1.000  1.00 20.00           P"
        )
        atom_index += 1
        residue_index += 1

    lines.append("END")
    return "\n".join(lines) + "\n"


class NvidiaNimClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def submit_and_wait(self, payload: dict) -> dict:
        if not self.settings.nim_base_url or not self.settings.nim_api_key:
            if not self.settings.allow_mock_nim:
                raise RuntimeError("NIM configuration missing and mock mode disabled")

            molecules = payload.get("inputs", [{}])[0].get("molecules", [])
            protein = molecules[0].get("sequence", "") if len(molecules) > 0 else ""
            rna = molecules[1].get("sequence", "") if len(molecules) > 1 else ""
            return {
                "status": "completed",
                "source": "mock",
                "job_id": None,
                "structure": _mock_structure_from_sequences(protein, rna),
            }

        predict_url = _join_url(self.settings.nim_base_url, self.settings.nim_predict_path)
        headers = {
            "Authorization": f"Bearer {self.settings.nim_api_key}",
            "Accept": "application/json",
        }

        try:
            initial = _http_json(
                method="POST",
                url=predict_url,
                payload=payload,
                headers=headers,
                timeout=self.settings.nim_timeout_sec,
            )
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"NIM request failed: {exc.code} {body}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"NIM request error: {exc.reason}") from exc

        if any(k in initial for k in ("structure", "pdb", "cif", "mmcif", "structures_with_scores", "structure_content")):
            initial["source"] = "nim-immediate"
            return initial

        job_id = initial.get("job_id") or initial.get("id")
        if not job_id:
            raise RuntimeError("NIM response did not include structure content or job id")

        status_url = _join_url(
            self.settings.nim_base_url,
            self.settings.nim_status_path_template.format(job_id=job_id),
        )

        for _ in range(self.settings.nim_max_poll_attempts):
            time.sleep(self.settings.nim_poll_interval_sec)
            poll = _http_json(
                method="GET",
                url=status_url,
                payload=None,
                headers=headers,
                timeout=self.settings.nim_timeout_sec,
            )

            state = str(poll.get("status", "")).lower()
            if state in {"succeeded", "completed", "done"}:
                poll["job_id"] = str(job_id)
                poll["source"] = "nim-polled"
                return poll

            if state in {"failed", "error", "cancelled"}:
                raise RuntimeError(f"NIM job failed: {poll}")

            if any(k in poll for k in ("structure", "pdb", "cif", "mmcif", "structures_with_scores", "structure_content")):
                poll["job_id"] = str(job_id)
                poll["source"] = "nim-polled"
                return poll

        raise TimeoutError("Timed out waiting for NVIDIA NIM folding job")
