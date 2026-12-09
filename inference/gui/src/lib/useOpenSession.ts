import { useCallback } from "react";

import { useAgent } from "../store/agentStore";
import { useChat } from "../store/chatStore";

/**
 * Open a saved session on the surface that owns it.
 *
 * An Agent run saves a normal session, so every list that offers chats — the
 * sidebar, the empty-state recents, global search, the command palette — used
 * to reopen an Agent conversation as a plain chat: no task, no tools, no work
 * header. Routing on the task that points at the session keeps the two views
 * honest without relying on a tag the user can edit.
 */
export function useOpenSession() {
  const openSession = useChat((state) => state.openSession);
  const setSurface = useChat((state) => state.setSurface);
  const tasks = useAgent((state) => state.tasks);
  const selectTask = useAgent((state) => state.select);

  return useCallback(
    (id: string) => {
      const task = tasks.find((row) => row.session_id === id);
      if (task) {
        setSurface("agent");
        void selectTask(task.id);
        return;
      }
      setSurface("chat");
      void openSession(id);
    },
    [tasks, selectTask, setSurface, openSession],
  );
}
