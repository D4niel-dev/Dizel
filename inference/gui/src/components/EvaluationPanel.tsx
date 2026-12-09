import { useCallback, useEffect, useMemo, useState } from "react";

import * as api from "../services/api";
import { Icon } from "./Icon";
import { ProviderAvatar } from "./ProviderAvatar";
import { Segmented } from "./Segmented";
import { formatWindow } from "../services/model";
import type { Scorecard } from "../types";

/**
 * Evaluation tab: scorecards as numbers, charts and a per-case table, with a
 * side-by-side comparison of any two models that have been scored.
 *
 * A scorecard target is either a local checkpoint path or the synthetic
 * `provider:<slug>/<model>` key used by the backend store. Both are opaque to
 * this component — it just asks for summaries, then the full cards it needs.
 */

type Mode = "numbers" | "gauges" | "columns" | "grouped" | "table";

interface Target {
  key: string;
  label: string;
  sub: string;
  avatar?: string | null;
  isLocal: boolean;
  provider?: string;
  model?: string;
}

const formatSize = (bytes: number) => {
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
  if (bytes >= 1_000_000) return `${Math.round(bytes / 1_000_000)} MB`;
  return `${Math.round(bytes / 1024)} KB`;
};

const pct = (value: number | null | undefined) =>
  value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`;

const delta = (a?: number, b?: number) => {
  if (a === undefined || b === undefined) return "";
  const points = Math.round((b - a) * 100);
  if (points === 0) return "±0";
  return `${points > 0 ? "+" : ""}${points} pts`;
};

function Gauge({ value, caption }: { value?: number; caption: string }) {
  const radius = 34;
  const circumference = 2 * Math.PI * radius;
  const amount = Math.max(0, Math.min(1, value ?? 0));
  return (
    <div className="ev-gauge-wrap">
      <svg className="ev-gauge" viewBox="0 0 88 88" role="img" aria-label={`${caption}: ${pct(value)}`}>
        <circle className="ev-gauge-track" cx="44" cy="44" r={radius} />
        <circle
          className="ev-gauge-fill"
          cx="44"
          cy="44"
          r={radius}
          strokeDasharray={`${circumference * amount} ${circumference}`}
          transform="rotate(-90 44 44)"
        />
        <text className="ev-gauge-text" x="44" y="49" textAnchor="middle">
          {value === undefined ? "—" : `${Math.round(amount * 100)}%`}
        </text>
      </svg>
      <span>{caption}</span>
    </div>
  );
}

function CategoryBars({ a, b }: { a?: Scorecard; b?: Scorecard }) {
  const categories = useMemo(() => {
    const set = new Set<string>();
    Object.keys(a?.by_category ?? {}).forEach((key) => set.add(key));
    Object.keys(b?.by_category ?? {}).forEach((key) => set.add(key));
    return Array.from(set).sort();
  }, [a, b]);

  if (categories.length === 0) {
    return <p className="ev-empty">This card has no per-category breakdown.</p>;
  }

  return (
    <div className="ev-bars">
      {categories.map((category) => {
        const av = a?.by_category?.[category];
        const bv = b?.by_category?.[category];
        return (
          <div className="ev-bar-row" key={category}>
            <span className="ev-bar-label" title={category}>
              {category.replace(/_/g, " ")}
            </span>
            <div className="ev-bar-lanes">
              <div className="ev-bar-track">
                <span className="ev-bar-fill is-a" style={{ width: `${(av ?? 0) * 100}%` }} />
                {av !== undefined && <b>{pct(av)}</b>}
              </div>
              {b && (
                <div className="ev-bar-track">
                  <span className="ev-bar-fill is-b" style={{ width: `${(bv ?? 0) * 100}%` }} />
                  {bv !== undefined && <b>{pct(bv)}</b>}
                </div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function StatTiles({ card, compareTo }: { card?: Scorecard; compareTo?: Scorecard }) {
  const stats: { label: string; value: string; hint?: string }[] = [
    {
      label: "Pass rate",
      value: card ? pct(card.pass_rate) : "—",
      hint: compareTo && card ? delta(compareTo.pass_rate, card.pass_rate) : undefined,
    },
    {
      label: "Passed",
      value: card ? `${card.passed} / ${card.total}` : "—",
    },
    {
      label: "Average score",
      value: card ? pct(card.avg_score) : "—",
      hint: compareTo && card ? delta(compareTo.avg_score, card.avg_score) : undefined,
    },
    {
      label: "Speed",
      value: card ? `${Math.round(card.tok_per_s || 0)} tok/s` : "—",
    },
  ];
  return (
    <div className="ev-stats">
      {stats.map((stat) => (
        <div className="ev-stat" key={stat.label}>
          <span>{stat.label}</span>
          <b>{stat.value}</b>
          {stat.hint && <small className={stat.hint.startsWith("+") ? "is-up" : "is-down"}>{stat.hint}</small>}
        </div>
      ))}
    </div>
  );
}

/** Vertical columns with a percentage graticule, inline SVG so no chart dep. */
function ColumnChart({
  a,
  b,
  colour = "a",
  grouped = false,
}: {
  a?: Scorecard;
  b?: Scorecard;
  colour?: "a" | "b";
  grouped?: boolean;
}) {
  const categories = useMemo(() => {
    const set = new Set<string>();
    Object.keys(a?.by_category ?? {}).forEach((key) => set.add(key));
    Object.keys(b?.by_category ?? {}).forEach((key) => set.add(key));
    return Array.from(set).sort();
  }, [a, b]);

  if (categories.length === 0) {
    return <p className="ev-empty">This card has no per-category breakdown.</p>;
  }

  const width = 620;
  const height = 280;
  const left = 42;
  const right = 14;
  const top = 26;
  const bottom = 66;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const slot = plotW / categories.length;
  const barW = grouped ? Math.min(26, slot * 0.28) : Math.min(46, slot * 0.52);
  const y = (value: number) => top + plotH * (1 - Math.max(0, Math.min(1, value)));
  const values = (card?: Scorecard) =>
    categories.map((category) => card?.by_category?.[category] ?? 0);
  const av = values(a);
  const bv = values(b);

  const highlighted = grouped
    ? -1
    : av.reduce((best, value, index) => (value > (av[best] ?? -1) ? index : best), 0);

  return (
    <div className="ev-column-wrap">
      <svg
        className="ev-columns"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={grouped ? "Pass rate by category, models A and B" : "Pass rate by category"}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
          <g key={tick}>
            <line className="ev-grid" x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} />
            <text className="ev-axis" x={left - 8} y={y(tick) + 3} textAnchor="end">
              {Math.round(tick * 100)}%
            </text>
          </g>
        ))}
        <line className="ev-baseline" x1={left} x2={width - right} y1={y(0)} y2={y(0)} />

        {categories.map((category, index) => {
          const cx = left + slot * (index + 0.5);
          const aX = grouped ? cx - barW - 2 : cx - barW / 2;
          const bX = cx + 2;
          const aY = y(av[index]);
          const bY = y(bv[index]);
          return (
            <g key={category}>
              {grouped ? (
                <>
                  <rect className="ev-col is-a" x={aX} y={aY} width={barW} height={y(0) - aY} rx="4" />
                  <rect className="ev-col is-b" x={bX} y={bY} width={barW} height={y(0) - bY} rx="4" />
                </>
              ) : (
                <>
                  <rect
                    className={"ev-col is-" + colour + (index === highlighted ? " is-highlight" : "")}
                    x={aX}
                    y={aY}
                    width={barW}
                    height={y(0) - aY}
                    rx="5"
                  />
                  {index === highlighted && (
                    <text className="ev-col-value" x={cx} y={aY - 8} textAnchor="middle">
                      {pct(av[index])}
                    </text>
                  )}
                </>
              )}
              <text
                className="ev-col-label"
                x={cx}
                y={y(0) + 18}
                textAnchor="end"
                transform={`rotate(-35 ${cx} ${y(0) + 18})`}
              >
                {category.replace(/_/g, " ")}
              </text>
            </g>
          );
        })}
      </svg>
      {grouped && (
        <div className="ev-legend">
          <span><i className="is-a" /> Model A</span>
          <span><i className="is-b" /> Model B</span>
        </div>
      )}
    </div>
  );
}

export function EvaluationPanel() {
  const [targets, setTargets] = useState<Target[]>([]);
  const [cards, setCards] = useState<Record<string, Scorecard>>({});
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [mode, setMode] = useState<Mode>("numbers");
  const [compare, setCompare] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [run, setRun] = useState<{ done: number; total: number } | null>(null);
  const [runMode, setRunMode] = useState("");
  /** Suite counts and mode list come from the benchmark files on disk. */
  const [suites, setSuites] = useState<api.SuiteInfo | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [models, providers] = await Promise.all([
        api.listModels(),
        api.listProviders(),
      ]);
      const all: Target[] = models.map((model) => ({
        key: model.path,
        label: model.display_name || model.name,
        sub: `${formatSize(model.size)} · ${model.kind.toUpperCase()}`,
        isLocal: true,
      }));

      for (const provider of providers) {
        if (provider.slug === "local" || (!provider.configured && provider.slug !== "ollama")) {
          continue;
        }
        try {
          const found = await api.listProviderModels(provider.slug);
          for (const model of found.models) {
            all.push({
              key: `provider:${provider.slug}/${model.id}`,
              label: model.name || model.id,
              sub: `${provider.name}${model.context_length ? ` · ${formatWindow(model.context_length)}` : ""}`,
              avatar: provider.avatar,
              isLocal: false,
              provider: provider.slug,
              model: model.id,
            });
          }
        } catch {
          /* a provider that will not answer simply has no scored models */
        }
      }

      // Read what is actually stored: a mode card's key is the base target
      // plus `#mode:...`, so match on the base and keep the variant as the
      // card's own key. Otherwise mode results are invisible in this tab.
      const summaries = await api.getAllScorecards();
      const byBase = new Map(all.map((target) => [target.key, target]));
      const scored: Target[] = [];
      for (const [key, summary] of Object.entries(summaries)) {
        if (!summary) continue;
        const [base, mode] = key.split("#mode:");
        const template = byBase.get(base);
        if (!template) continue;
        scored.push(
          mode
            ? { ...template, key, label: `${template.label} · ${mode}` }
            : template,
        );
      }
      const entries = await Promise.all(
        scored.map(async (target) => {
          try {
            return [target.key, await api.getScorecard(target.key)] as const;
          } catch {
            return null;
          }
        }),
      );
      const full: Record<string, Scorecard> = {};
      entries.forEach((entry) => {
        if (entry) full[entry[0]] = entry[1];
      });

      setTargets(scored);
      setCards(full);
      setA((prev) => (full[prev] ? prev : Object.keys(full)[0] ?? ""));
      setB((prev) => (full[prev] ? prev : Object.keys(full)[1] ?? ""));
    } catch (problem) {
      setError((problem as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    void api.getSuites().then(setSuites).catch(() => undefined);
  }, [load]);

  // Poll only while a run is in flight; a finished card appears on refresh.
  useEffect(() => {
    if (!run) return;
    const id = window.setInterval(() => {
      void api
        .scorecardRunStatus()
        .then((state) => {
          if (!state.running) {
            setRun(null);
            void load();
          } else {
            setRun({ done: state.done, total: state.total });
          }
        })
        .catch(() => setRun(null));
    }, 1000);
    return () => window.clearInterval(id);
  }, [run, load]);

  const startRun = async () => {
    const target = targets.find((item) => item.key === a);
    if (!target) return;
    setRun({ done: 0, total: 0 });
    try {
      const result = await api.startScorecardRun({
        ...(target.isLocal ? {} : { provider: target.provider, model: target.model }),
        ...(runMode ? { mode: runMode } : {}),
      });
      if (!result.started) {
        setRun(null);
        setError(result.error ?? "Could not start the evaluation.");
      }
    } catch (problem) {
      setRun(null);
      setError((problem as Error).message);
    }
  };

  const select = (value: string, onChange: (next: string) => void, label: string) => (
    <label className="ev-picker">
      <span className="ev-picker-label">{label}</span>
      <span className="ev-picker-row">
        <select
          className="set-select"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          aria-label={`Model ${label}`}
        >
          {targets.length === 0 && <option value="">No scored models yet</option>}
          {targets.map((target) => (
            <option key={target.key} value={target.key}>
              {target.label} — {target.sub}
            </option>
          ))}
        </select>
      </span>
    </label>
  );

  return (
    <section className="ev-root" aria-label="Evaluation">
      <header className="ev-head">
        <div>
          <h2>Model evaluation</h2>
          <p>
            Scorecards from the {suites?.core.cases ?? "core"} case suite. Numbers,
            charts and per-case detail — compare any two models that have been scored.
          </p>
        </div>
        <div className="ev-head-actions">
          <Segmented
            ariaLabel="Display mode"
            value={mode}
            onChange={(value) => {
              setMode(value as Mode);
              // A grouped chart is a comparison by definition: show both
              // pickers so the second model is not a mystery.
              if (value === "grouped") setCompare(true);
            }}
            options={[
              { value: "numbers", label: "Numbers" },
              { value: "gauges", label: "Gauges" },
              { value: "columns", label: "Columns" },
              { value: "grouped", label: "Grouped" },
              { value: "table", label: "Cases" },
            ]}
          />
          <button
            className="btn small"
            onClick={() => void load()}
            disabled={loading || Boolean(run)}
            title="Refresh scorecards"
            aria-label="Refresh scorecards"
          >
            <Icon name="refresh" size={13} />
          </button>
        </div>
      </header>

      {error && (
        <p className="ev-error" role="alert">
          {error}
        </p>
      )}

      <div className="ev-controls">
        {select(a, setA, "A")}
        <button
          className={"btn small ev-compare" + (compare ? " primary" : "")}
          onClick={() => setCompare((value) => !value)}
          aria-pressed={compare}
          disabled={targets.length < 2}
        >
          <Icon name="compare" size={13} />
          {compare ? "Comparing" : "Compare"}
        </button>
        {compare && select(b, setB, "B")}
        <select
          className="set-select ev-run-mode"
          value={runMode}
          onChange={(event) => setRunMode(event.target.value)}
          aria-label="Evaluation mode"
          title="Profile used for a new evaluation"
        >
          <option value="">
            Core suite{suites ? ` · ${suites.core.cases}` : ""}
          </option>
          {(suites?.modes ?? []).map((mode) => (
            <option key={mode.id} value={mode.id}>
              {mode.label} · {mode.cases}
            </option>
          ))}
        </select>
        <button
          className="btn small ev-run"
          onClick={() => void startRun()}
          disabled={!a || Boolean(run)}
        >
          <Icon name="refresh" size={13} />
          {run ? `Evaluating ${run.done}/${run.total || "…"}` : "Re-run"}
        </button>
      </div>

      {loading ? (
        <div className="ev-loading">
          <span className="mini-spin" /> Reading scorecards…
        </div>
      ) : targets.length === 0 ? (
        <div className="ev-empty-state">
          <Icon name="listChecks" size={22} />
          <b>No scorecards yet</b>
          <span>
            Open the model picker and choose <em>Run scorecard</em>, then come back here.
          </span>
        </div>
      ) : mode === "grouped" ? (
        <div className="ev-body">
          <article className="ev-card ev-card-wide">
            <div className="ev-card-head">
              <div>
                <b>Category breakdown</b>
                <small>Pass rate per category for both models</small>
              </div>
            </div>
            <ColumnChart a={cards[a]} b={cards[b]} grouped />
          </article>
        </div>
      ) : (
        <div className={"ev-body" + (compare ? " is-compare" : "")}>
          {(compare ? [a, b] : [a]).map((key, index) => {
            const card = cards[key];
            const target = targets.find((item) => item.key === key);
            if (!card || !target) return null;
            return (
              <article className="ev-card" key={key}>
                <div className="ev-card-head">
                  <ProviderAvatar
                    avatar={target.avatar}
                    logo={target.isLocal}
                    size={22}
                  />
                  <div>
                    <b>{target.label}</b>
                    <small>
                      {target.sub} · {card.evaluated_at || "unknown date"}
                    </small>
                  </div>
                  <span className="ev-card-tag">
                    v{card.suite_version ?? "?"} · {card.total} cases
                  </span>
                </div>

                {mode === "numbers" && (
                  <>
                    <StatTiles
                      card={card}
                      compareTo={index === 1 ? cards[a] : undefined}
                    />
                    <CategoryBars a={index === 1 ? cards[a] : card} b={index === 1 ? card : undefined} />
                  </>
                )}

                {mode === "gauges" && (
                  <div className="ev-chart">
                    <Gauge value={card.pass_rate} caption="Pass rate" />
                    <Gauge value={card.avg_score} caption="Average score" />
                    <CategoryBars
                      a={index === 1 ? cards[a] : card}
                      b={index === 1 ? card : undefined}
                    />
                  </div>
                )}

                {mode === "columns" && (
                  <ColumnChart
                    a={card}
                    colour={index === 1 ? "b" : "a"}
                  />
                )}

                {mode === "table" && (
                  <div className="ev-table-wrap">
                    <table className="ev-table">
                      <thead>
                        <tr>
                          <th>Case</th>
                          <th>Category</th>
                          <th>Result</th>
                          <th>Score</th>
                          <th>Time</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(card.cases ?? []).map((item) => (
                          <tr key={item.id}>
                            <td className="ev-mono">{item.id}</td>
                            <td>{item.category.replace(/_/g, " ")}</td>
                            <td>
                              <span className={item.passed ? "ev-pass" : "ev-fail"}>
                                {item.passed ? "Pass" : "Fail"}
                              </span>
                            </td>
                            <td className="ev-mono">{pct(item.score)}</td>
                            <td className="ev-mono">{Math.round(item.duration_ms)}ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
