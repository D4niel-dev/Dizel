import { MessageBubble } from "./MessageBubble";
import type { Message } from "../types";

export function Transcript({
  messages,
  flashId,
}: {
  messages: Message[];
  flashId: string | null;
}) {
  return (
    <>
      {messages.map((message) => (
        <MessageBubble
          key={message.id}
          message={message}
          flash={flashId === message.id}
        />
      ))}
    </>
  );
}
