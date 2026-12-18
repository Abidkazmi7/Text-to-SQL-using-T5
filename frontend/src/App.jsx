import { useEffect, useRef, useState } from 'react';
import { ChevronDown, LoaderCircle } from 'lucide-react';
import { listDatabases, listExamples, runQuery } from './api.js';

const defaultDatabase = 'concert_singer';
const exampleGroups = [['correct', 'Correct'], ['wrong', 'Wrong']];

function ExampleQuestions({ dbId, pending, onSelect }) {
  const [questions, setQuestions] = useState(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    listExamples(dbId, controller.signal)
      .then(setQuestions)
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => controller.abort();
  }, [dbId, attempt]);

  return (
    <>
      {error ? (
        <div className="examples-feedback">
          <p className="error" role="alert">Could not load example questions.</p>
          <button
            type="button"
            className="retry"
            onClick={() => {
              setError(false);
              setAttempt((value) => value + 1);
            }}
          >
            Retry examples
          </button>
        </div>
      ) : questions ? (
        <>
          {exampleGroups.map(([category, label]) => (
            <div className="example-group" role="group" aria-label={label} key={category}>
              <p className="example-label">{label}</p>
              {questions[category].length ? (
                <ul>
                  {questions[category].map((question) => (
                    <li key={question}>
                      <button type="button" disabled={pending} onClick={() => onSelect(question)}>
                        {question}
                      </button>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="examples-feedback muted">No {category} results in this evaluation.</p>
              )}
            </div>
          ))}
        </>
      ) : (
        <p className="examples-feedback muted" role="status">Loading examples…</p>
      )}
    </>
  );
}

function QueryResults({ result, error, pending }) {
  let summary = '';
  if (result) {
    const rowCount = result.rows.length;
    if (rowCount === 0) summary = 'No matching rows';
    else if (result.truncated) summary = `First ${rowCount} rows shown`;
    else summary = `${rowCount} ${rowCount === 1 ? 'row' : 'rows'} returned`;
  }

  return (
    <section className="output" aria-labelledby="results-heading" aria-busy={pending}>
      <div className="panel-heading">
        <h2 id="results-heading">Results</h2>
        <span className="muted result-summary" role="status">{summary}</span>
      </div>
      {error && <p className="error output-message" role="alert">{error.message}</p>}
      {!result && !error && (
        <div className="empty-state" role="status">
          <p>{pending ? 'Generating and running SQL…' : 'Run a question to see results here.'}</p>
        </div>
      )}
      {result && (
        <div className="table-scroll" role="region" aria-label="Query results table" tabIndex={0}>
          <table aria-label="Query results">
            <thead>
              <tr>{result.columns.map((name, index) => <th scope="col" key={index}>{name}</th>)}</tr>
            </thead>
            <tbody>
              {result.rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((value, index) => (
                    <td key={index}>{value === null ? <span className="null-value">NULL</span> : value}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export default function App() {
  const [databases, setDatabases] = useState([]);
  const [dbId, setDbId] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [catalogAttempt, setCatalogAttempt] = useState(0);
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [pending, setPending] = useState(false);
  const inputRef = useRef(null);
  const examplesRef = useRef(null);
  const sql = result?.sql ?? error?.sql;

  useEffect(() => {
    const controller = new AbortController();
    listDatabases(controller.signal)
      .then((items) => {
        if (items.length === 0) {
          setCatalogError('No databases are available.');
          return;
        }
        setDatabases(items);
        setDbId(items.includes(defaultDatabase) ? defaultDatabase : items[0]);
      })
      .catch(() => {
        if (!controller.signal.aborted) setCatalogError('Could not load databases.');
      });
    return () => controller.abort();
  }, [catalogAttempt]);

  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 641px)');
    const syncDisclosure = () => {
      examplesRef.current.open = desktop.matches;
    };
    syncDisclosure();
    desktop.addEventListener('change', syncDisclosure);
    return () => desktop.removeEventListener('change', syncDisclosure);
  }, []);

  async function submit(event) {
    event.preventDefault();
    const text = question.trim();
    if (!dbId || !text || pending) return;

    setPending(true);
    setResult(null);
    setError(null);
    try {
      setResult(await runQuery(dbId, text));
    } catch (cause) {
      setError(cause);
    } finally {
      setPending(false);
    }
  }

  function changeDatabase(event) {
    setDbId(event.target.value);
    setResult(null);
    setError(null);
  }

  function retryCatalog() {
    setCatalogError('');
    setCatalogAttempt((attempt) => attempt + 1);
  }

  function submitOnEnter(event) {
    if (
      event.key === 'Enter' && !event.shiftKey && !event.ctrlKey &&
      !event.metaKey && !event.altKey && !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      event.currentTarget.form.requestSubmit();
    }
  }

  return (
    <>
      <a className="skip-link" href="#workspace">Skip to query workspace</a>
      <main className="workspace" id="workspace" tabIndex={-1}>
        <header className="intro">
          <h1>Text to SQL</h1>
          <p>Ask a question in plain English.</p>
        </header>

        <aside className="sidebar" aria-label="Database and examples">
          <div className="database">
            <p className="dataset">Spider dataset</p>
            <label htmlFor="database">Database</label>
            <div className="select">
              <select id="database" value={dbId} onChange={changeDatabase} disabled={!databases.length || pending}>
                {!databases.length && <option value="">{catalogError ? 'Unavailable' : 'Loading databases…'}</option>}
                {databases.map((id) => <option key={id} value={id}>{id}</option>)}
              </select>
              <ChevronDown aria-hidden="true" size={16} />
            </div>
            {catalogError && (
              <div className="catalog-error">
                <p className="error" role="alert">{catalogError}</p>
                <button type="button" className="retry" onClick={retryCatalog}>Retry</button>
              </div>
            )}
          </div>
          <details className="examples" ref={examplesRef} hidden={!dbId}>
            <summary>Example questions</summary>
            {dbId && (
              <ExampleQuestions
                key={dbId}
                dbId={dbId}
                pending={pending}
                onSelect={(example) => {
                  setQuestion(example);
                  inputRef.current.focus();
                }}
              />
            )}
          </details>
        </aside>

        <div className="query-area">
          <form className="query-form" onSubmit={submit}>
            <div className="question">
              <label htmlFor="question">Your question</label>
              <textarea
                id="question"
                ref={inputRef}
                rows={2}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={submitOnEnter}
                placeholder="Type a question about this database"
                maxLength={500}
                readOnly={pending}
                required
              />
            </div>
            <button type="submit" className="run-button" disabled={!dbId || !question.trim() || pending}>
              {pending && <LoaderCircle className="spinner" size={16} aria-hidden="true" />}
              {pending ? 'Running query…' : 'Run query'}
            </button>
          </form>
          {sql && (
            <section className="sql" aria-labelledby="sql-heading">
              <h2 id="sql-heading">Generated SQL</h2>
              <pre tabIndex={0} aria-labelledby="sql-heading"><code>{sql}</code></pre>
            </section>
          )}
          <QueryResults result={result} error={error} pending={pending} />
        </div>
      </main>
    </>
  );
}
