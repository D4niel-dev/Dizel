import { useEffect, useState } from "react";

import { Icon } from "./Icon";
import { useChat } from "../store/chatStore";
import { assistantTurnIndex } from "../lib/variants";
import { getFeedback, persistFeedback } from "../lib/feedback";
import { modelName } from "../services/model";
import type { FeedbackRating, MessageFeedback } from "../types";

export function MessageFeedbackControls({
  messageId,
  content,
}: {
  messageId: string;
  content: string;
}) {
  const sessionId = useChat((state) => state.sessionId);
  const feedbackRevision = useChat((state) => state.feedbackRevision);
  const [feedback, setFeedback] = useState<MessageFeedback | null>(null);

  useEffect(() => {
    const current = useChat.getState();
    const turn = assistantTurnIndex(current.messages, messageId);
    setFeedback(getFeedback(current.sessionId, turn, content));
  }, [sessionId, messageId, content, feedbackRevision]);

  const persist = (entry: MessageFeedback | null) => {
    const current = useChat.getState();
    const turn = assistantTurnIndex(current.messages, messageId);
    if (!current.sessionId || turn < 0) return;

    const index = current.messages.findIndex((message) => message.id === messageId);
    const prompt =
      [...current.messages.slice(0, Math.max(0, index))]
        .reverse()
        .find((message) => message.role === "user")?.content ?? "";
    const status = current.status;

    persistFeedback({
      sessionId: current.sessionId,
      turn,
      content,
      prompt,
      model: status?.api_model || modelName(status),
      provider: status?.provider || "local",
      entry,
    });
  };

  const choose = (rating: FeedbackRating) => {
    const same = feedback?.rating === rating;
    const next: MessageFeedback = {
      rating,
      reasons: same ? feedback.reasons : [],
      note: same ? feedback.note : "",
      createdAt: Date.now(),
    };
    setFeedback(next);
    persist(next);
    useChat.getState().openFeedback(messageId, rating);
  };

  const positive = feedback?.rating === "up";
  const negative = feedback?.rating === "down";

  return (
    <span className="feedback-actions" role="group" aria-label="Rate this response">
      <button
        type="button"
        className={`act act-icon${positive ? " is-up" : ""}`}
        aria-pressed={positive}
        aria-label={positive ? "Edit positive feedback" : "Good response"}
        title={positive ? "Edit positive feedback" : "Good response"}
        onClick={() => choose("up")}
      >
        <Icon name="thumbUp" size={13} />
      </button>
      <button
        type="button"
        className={`act act-icon${negative ? " is-down" : ""}`}
        aria-pressed={negative}
        aria-label={negative ? "Edit negative feedback" : "Bad response"}
        title={negative ? "Edit negative feedback" : "Bad response"}
        onClick={() => choose("down")}
      >
        <Icon name="thumbDown" size={13} />
      </button>
    </span>
  );
}
