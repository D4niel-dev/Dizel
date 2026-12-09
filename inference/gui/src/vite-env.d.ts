/// <reference types="vite/client" />

import type { AttachmentFile, SidecarInfo, SystemStats, UpdateState } from "./types";

declare global {
  interface Window {
    dizel?: {
      platform: string;
      getSidecar(): Promise<{ info: SidecarInfo | null; error: string }>;
      onSidecarReady(cb: (info: SidecarInfo) => void): () => void;
      onSidecarError(cb: (message: string) => void): () => void;
      attention(): void;
      onSidecarDown(cb: (info: { code: number | null; signal: string | null }) => void): () => void;
      restartSidecar(): Promise<{
        ok: boolean;
        info?: SidecarInfo;
        error?: string;
      }>;
      window: {
        minimize(): void;
        toggleMaximize(): void;
        close(): void;
        state(): Promise<{ maximized: boolean; fullscreen: boolean }>;
        onMaximizeChange(cb: (maximized: boolean) => void): () => void;
      };
      openExternal(url: string): Promise<boolean>;
      openInEditor(target: string): Promise<{ ok: boolean; error?: string }>;
      updates?: {
        getState(): Promise<UpdateState>;
        check(): Promise<UpdateState>;
        download(): Promise<UpdateState>;
        install(): Promise<{ ok: boolean; opened?: boolean }>;
        openRelease(): Promise<boolean>;
        setAutoCheck(enabled: boolean): Promise<UpdateState>;
        onStatus(cb: (state: UpdateState) => void): () => void;
      };
      readClipboardText(): Promise<string>;
      pickFiles(kind: "attachment" | "checkpoint" | "image"): Promise<string[]>;
      pickFolder(): Promise<string[]>;
      pickDirectory(): Promise<string>;
      saveJson(
        defaultName: string,
        json: string,
      ): Promise<string | { error: string } | null>;
      onNewChat(callback: () => void): () => void;
      /** A chat handed over by `dizel://session/<id>` or `--session=<id>`. */
      pendingSession(): Promise<string>;
      onOpenSession(callback: (sessionId: string) => void): () => void;
      openInTerminal(
        sessionId: string,
      ): Promise<{ ok: boolean; error?: string }>;
      pathForFile(file: File): string;
      readDataUrl(
        path: string,
      ): Promise<{ ok: boolean; dataUrl?: string; size?: number; error?: string }>;
      revealInFolder(path: string): Promise<{ ok: boolean; error?: string }>;
      openPath(path: string): Promise<{ ok: boolean; error?: string }>;
      saveText(options: {
        defaultName: string;
        contents: string;
      }): Promise<{ ok: boolean; path?: string; canceled?: boolean; error?: string }>;
      readTextFile(path: string): Promise<AttachmentFile>;
      listDirectory(
        path: string,
        root: string,
      ): Promise<{
        ok: boolean;
        root?: string;
        path?: string;
        entries?: { name: string; path: string; dir: boolean }[];
        truncated?: boolean;
        error?: string;
      }>;
      terminal: {
        start(options: {
          command: string;
          cwd: string;
          root: string;
          shell: "powershell" | "cmd" | "bash";
        }): Promise<{ ok: boolean; id?: string; error?: string }>;
        stop(id: string): Promise<{ ok: boolean }>;
        onData(
          cb: (event: { id: string; stream: "stdout" | "stderr"; text: string }) => void,
        ): () => void;
        onExit(cb: (event: { id: string; code: number | null }) => void): () => void;
      };
      systemStats(): Promise<SystemStats>;
      setZoom(factor: number): void;
    };
  }
}

export {};
