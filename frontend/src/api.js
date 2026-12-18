async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('Could not reach the query service. Try again.');
  }
  const data = await response.json().catch(() => null);
  if (response.ok && data !== null) return data;

  const detail = data?.detail;
  const message = typeof detail === 'string' ? detail : detail?.message;
  const error = new Error(message || 'Could not reach the query service. Try again.');
  error.sql = detail?.sql;
  throw error;
}

export function listDatabases(signal) {
  return request('/api/databases', { signal });
}

export function listExamples(dbId, signal) {
  return request(`/api/databases/${encodeURIComponent(dbId)}/examples?grouped=true`, { signal });
}

export function runQuery(dbId, question) {
  return request('/api/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ db_id: dbId, question }),
  });
}
