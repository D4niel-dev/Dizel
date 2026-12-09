new Promise((resolve) => {
  const results = [];
  const check = (name, ok, detail) =>
    results.push({ name, ok: ok === true, detail });
  const waitFor = (fn, tries = 40) =>
    new Promise((done) => {
      const tick = () => {
        let value = false;
        try {
          value = fn();
        } catch {
          value = false;
        }
        if (value || tries-- <= 0) return done(value);
        setTimeout(tick, 100);
      };
      tick();
    });

  void (async () => {
    const snapshot = await window.dizel.getSidecar();
    check(
      "sidecar failure: snapshot retains the early error",
      Boolean(snapshot.error) && snapshot.info === null,
      { hasInfo: snapshot.info !== null, error: snapshot.error },
    );
    const reached = await waitFor(() =>
      Boolean(window.__dizel?.getState().bootError),
    );
    const state = window.__dizel?.getState();
    check(
      "sidecar failure: shell remains mounted with an actionable error",
      reached && state.phase === "shell" && state.booted === false,
      { reached, phase: state?.phase, bootError: state?.bootError },
    );
    const failed = results.filter((result) => !result.ok);
    resolve(JSON.stringify({
      passed: results.length - failed.length,
      total: results.length,
      failed,
      results,
    }));
  })().catch((error) => resolve(JSON.stringify({
    fatal: String(error),
    passed: 0,
    total: 1,
    failed: [{ name: "sidecar failure harness", ok: false, detail: String(error) }],
    results: [],
  })));
});
