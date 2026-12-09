import { flushSync } from "react-dom";

import { useChat } from "../store/chatStore";

/**
 * Chat and Agent are the app's two surfaces. The switch owns the center of the
 * workspace header, on the same line as model status and the view utilities,
 * so the title bar stays pure window chrome.
 */
export function SurfaceTabs() {
  const surface = useChat((state) => state.surface);
  const setSurface = useChat((state) => state.setSurface);

  const switchTo = (next: "chat" | "agent", keyboard: boolean) => {
    if (next === surface) return;

    const focusActive = () => {
      window.requestAnimationFrame(() => {
        document
          .querySelector<HTMLButtonElement>(".surface-tab.is-active")
          ?.focus({ preventScroll: true });
      });
    };

    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const run = () => {
      if (typeof document.startViewTransition !== "function" || reduceMotion) {
        setSurface(next);
        if (keyboard) focusActive();
        return;
      }

      let clearMovingModel = () => {};
      try {
        // The outgoing room is hidden at once. The incoming room starts offset
        // by the composer's own vertical delta, so both travel together and
        // neither is left floating over an empty middle.
        const oldTop = document
          .querySelector<HTMLElement>(".composer-wrap")
          ?.getBoundingClientRect().top;
        const oldModelLeft = document
          .querySelector<HTMLElement>('[data-capability="model.switch"]')
          ?.getBoundingClientRect().left;
        const transition = document.startViewTransition(() => {
          flushSync(() => setSurface(next));
          // A tab switch is not a fresh page. The incoming room's own entry
          // animations start from opacity: 0, so the snapshot captured here
          // would be blank; mark this mount as arriving and let the shared
          // transition, not the page entrance, carry it in.
          document
            .querySelectorAll<HTMLElement>(
              ".welcome, .stream-wrap, .ag-work, .ag-run, .composer-wrap, .status-pill",
            )
            .forEach((node) => node.classList.add("is-surface-arriving"));
          if (next === "agent") {
            const composer = document.querySelector<HTMLElement>(".ag-work-composer");
            const tray = document.querySelector<HTMLElement>(".ag-work-tray");
            composer?.classList.add("is-tray-occluding");
            tray?.classList.add("is-tray-moving");
            window.setTimeout(() => {
              composer?.classList.remove("is-tray-occluding");
              tray?.classList.remove("is-tray-moving");
            }, 520);
          }
          const newTop = document
            .querySelector<HTMLElement>(".composer-wrap")
            ?.getBoundingClientRect().top;
          if (oldTop != null && newTop != null) {
            document.documentElement.style.setProperty(
              "--surface-room-shift",
              `${oldTop - newTop}px`,
            );
          }
          // Slide the model chip sideways inside the arriving bar. The view
          // transition keeps the group at the new slot; this offset only feeds
          // the image's horizontal start pose. Stop at the mic: starting from
          // Agent's slot would put Chat's chip on top of the mic.
          const newModel = document.querySelector<HTMLElement>(
            '[data-capability="model.switch"]',
          );
          const mic = newModel
            ?.closest(".composer-bar")
            ?.querySelector<HTMLElement>(":scope > .bar-btn");
          if (newModel && oldModelLeft != null) {
            const newModelLeft = newModel.getBoundingClientRect().left;
            const micLeft = mic?.getBoundingClientRect().left;
            const startLeft =
              micLeft == null
                ? oldModelLeft
                : Math.min(oldModelLeft, micLeft - 10 - newModel.offsetWidth);
            document.documentElement.style.setProperty(
              "--surface-model-dx",
              `${startLeft - newModelLeft}px`,
            );
            // The snapshot has a transparent bar behind it, so the outgoing
            // control would read through the moving label. Give the travelling
            // chip a quiet pill for its short trip.
            newModel.classList.add("is-surface-moving");
            clearMovingModel = () =>
              newModel.classList.remove("is-surface-moving");
          }
        });
        void transition.finished.finally(() => {
          clearMovingModel();
          if (keyboard) focusActive();
        });
      } catch {
        // A second switch before the first transition settles: still change
        // surfaces rather than leaving the old button active.
        clearMovingModel();
        setSurface(next);
        if (keyboard) focusActive();
      }
    };

    // Leaving the Agent is the one direction the view transition cannot show
    // live: the outgoing surface is hidden at once. Retract the tray first,
    // then let the room swap. Entering the Agent plays the reverse in CSS.
    if (surface === "agent" && next === "chat" && !reduceMotion) {
      const tray = document.querySelector<HTMLElement>(".ag-work-tray");
      if (tray && !tray.classList.contains("is-tray-leaving")) {
        const composer = tray.closest<HTMLElement>(".ag-work-composer");
        composer?.classList.add("is-tray-occluding");
        let settled = false;
        let fallback = 0;
        const complete = () => {
          if (settled) return;
          settled = true;
          tray.removeEventListener("transitionend", onEnd);
          window.clearTimeout(fallback);
          run();
        };
        const onEnd = (event: TransitionEvent) => {
          if (event.target !== tray || event.propertyName !== "transform") return;
          complete();
        };
        tray.addEventListener("transitionend", onEnd);
        fallback = window.setTimeout(complete, 800);
        tray.classList.add("is-tray-leaving");
        return;
      }
    }

    run();
  };

  return (
    <nav className="surface-tabs" aria-label="Primary surfaces">
      <button
        type="button"
        className={"surface-tab" + (surface === "chat" ? " is-active" : "")}
        onClick={(event) => switchTo("chat", event.detail === 0)}
        aria-current={surface === "chat" ? "page" : undefined}
      >
        Chat
      </button>
      <button
        type="button"
        className={"surface-tab" + (surface === "agent" ? " is-active" : "")}
        onClick={(event) => switchTo("agent", event.detail === 0)}
        aria-current={surface === "agent" ? "page" : undefined}
      >
        Agent
      </button>
    </nav>
  );
}
