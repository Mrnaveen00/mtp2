import { useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

function normalizeProtein(seq) {
  return seq.toUpperCase().replace(/[^A-Z]/g, "");
}

function normalizeRna(seq) {
  return seq.toUpperCase().replace(/[^AUCG]/g, "");
}

function App() {
  const [proteinSequence, setProteinSequence] = useState("");
  const [rnaSequence, setRnaSequence] = useState("");
  const [jobName, setJobName] = useState("demo_run_001");
  const [status, setStatus] = useState("Idle");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const isValidInput = useMemo(() => {
    return normalizeProtein(proteinSequence).length > 0 && normalizeRna(rnaSequence).length > 0;
  }, [proteinSequence, rnaSequence]);

  async function onSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);

    const normalizedProtein = normalizeProtein(proteinSequence);
    const normalizedRna = normalizeRna(rnaSequence);

    if (!normalizedProtein || !normalizedRna) {
      setError("Please enter valid protein and RNA sequences.");
      return;
    }

    setLoading(true);
    try {
      setStatus("Sending to NVIDIA NIM...");

      const payload = {
        protein_sequence: normalizedProtein,
        rna_sequence: normalizedRna,
        metadata: {
          job_name: jobName || "demo_run_001",
        },
      };

      setStatus("Folding in Cloud...");
      const response = await fetch(`${API_BASE_URL}/predict-affinity`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || `Request failed with status ${response.status}`);
      }

      setStatus("Running Affinity ML Model...");
      const data = await response.json();
      setResult(data);
      setStatus("Completed");
    } catch (err) {
      setStatus("Failed");
      setError(err instanceof Error ? err.message : "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <section className="card">
        <h1>MTP2 Protein-RNA Affinity Predictor</h1>
        <p className="muted">Enter one protein sequence and one RNA sequence to get an approximate binding affinity.</p>

        <form onSubmit={onSubmit} className="form">
          <label htmlFor="protein">Protein Sequence</label>
          <textarea
            id="protein"
            rows={7}
            placeholder="Example: MKTAYIAKQRQISFVKSHFS..."
            value={proteinSequence}
            onChange={(e) => setProteinSequence(e.target.value)}
            disabled={loading}
          />

          <label htmlFor="rna">RNA Sequence (A/U/C/G)</label>
          <textarea
            id="rna"
            rows={5}
            placeholder="Example: AUGCUAACG..."
            value={rnaSequence}
            onChange={(e) => setRnaSequence(e.target.value)}
            disabled={loading}
          />

          <label htmlFor="jobName">Job Name</label>
          <input
            id="jobName"
            type="text"
            value={jobName}
            onChange={(e) => setJobName(e.target.value)}
            disabled={loading}
          />

          <button type="submit" disabled={loading || !isValidInput}>
            {loading ? "Running..." : "Predict Affinity"}
          </button>
        </form>

        <div className="status-block">
          <strong>Status:</strong> <span>{status}</span>
        </div>

        {error ? <div className="error">{error}</div> : null}

        {result ? (
          <div className="result">
            <h2>Prediction Result</h2>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </div>
        ) : null}
      </section>
    </main>
  );
}

export default App;
