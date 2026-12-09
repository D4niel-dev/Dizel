import { useEffect, useId, useRef } from "react";

import { Icon } from "./Icon";
import type { FeedbackDialogState } from "../store/chatStore";
import type { FeedbackRating } from "../types";

const OPTIONS: Record<FeedbackRating, string[]> = {
  up: ["Accurate", "Clear", "Helpful", "Well formatted"],
  down: ["Incorrect", "Incomplete", "Off-topic", "Unclear", "Too long"],
};

export interface FeedbackDialogProps {
  state: FeedbackDialogState;
  onDraftChange: (reasons: string[], note: string) => void;
  onSave: () => void;
  onSkip: () => void;
  onRemove: () => void;
}

export function FeedbackDialog({
  state,
  onDraftChange,
  onSave,
  onSkip,
  onRemove,
}: FeedbackDialogProps) {
  const noteRef = useRef<HTMLTextAreaElement>(null);
  const skipRef = useRef(onSkip);
  const titleId = useId();
  const noteId = useId();

  useEffect(() => {
    skipRef.current = onSkip;
  }, [onSkip]);

  useEffect(() => {
    noteRef.current?.focus();
  }, []);

  const toggle = (option: string) => {
    const next = state.reasons.includes(option)
      ? state.reasons.filter((item) => item !== option)
      : [...state.reasons, option];
    onDraftChange(next, state.note);
  };

  const positive = state.rating === "up";

  return (
    <>
      <div className="feedback-head">
        <span className="feedback-mark" aria-hidden="true">
          <Icon name={positive ? "thumbUp" : "thumbDown"} size={18} />
        </span>
        <div className="feedback-heading">
          <h2 id={titleId}>{positive ? "Good response" : "What went wrong?"}</h2>
          <p>
            The rating is saved locally. Add a reason or note if you want — it&apos;s
            optional.
          </p>
        </div>
        <button className="modal-x" onClick={() => skipRef.current()} aria-label="Close feedback">
          <Icon name="close" size={13} />
        </button>
      </div>

      <div className="feedback-body">
        <div className="feedback-chips" role="group" aria-label="Reason">
          {OPTIONS[state.rating].map((option) => (
            <button
              key={option}
              type="button"
              className="feedback-chip"
              aria-pressed={state.reasons.includes(option)}
              onClick={() => toggle(option)}
            >
              {option}
            </button>
          ))}
        </div>

        <label className="feedback-note" htmlFor={noteId}>
          <span>
            {positive ? "Anything else that was good?" : "What was wrong?"}
            <em>optional</em>
          </span>
          <textarea
            ref={noteRef}
            id={noteId}
            value={state.note}
            maxLength={600}
            rows={3}
            onChange={(event) => onDraftChange(state.reasons, event.target.value)}
            placeholder={
              positive
                ? "e.g. The code example was correct and easy to run."
                : "e.g. It missed the part about…"
            }
          />
        </label>
      </div>

      <footer className="feedback-foot">
        {state.hasFeedback && (
          <button className="btn ghost feedback-remove" onClick={onRemove}>
            Remove feedback
          </button>
        )}
        <span className="spacer" />
        <button className="btn ghost" onClick={() => skipRef.current()}>
          Skip note
        </button>
        <button className="btn primary" onClick={onSave}>
          Save feedback
        </button>
      </footer>
    </>
  );
}
