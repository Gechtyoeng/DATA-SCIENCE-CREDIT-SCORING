async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api/${path}`, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Can't reach the scoring service. Check that the API is running.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : null;
    throw new Error(detail ?? "Can't reach the scoring service. Check that the API is running.");
  }
  return response.json();
}

const post = (path, body, signal) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

export const getScale = () => request("scale");
export const getReport = () => request("report");
export const assess = (borrower, signal) => post("assess", borrower, signal);
export const whatIf = (borrower, signal) => post("what-if", borrower, signal);
