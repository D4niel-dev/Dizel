(() => {
  return new Promise((resolve) => {
    const store = window.__dizel;
    const results = [];
    const errors = [];
    const filter = window.__DIZEL_SMOKE_FILTER || "";
    const expectedOsReduced = window.__DIZEL_SMOKE_REDUCED === true;
    const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

    const check = (name, fn) => {
      if (filter && !name.includes(filter)) return;
      try {
        const value = fn();
        results.push({
          name,
          ok: value === true || Boolean(value && value.ok === true),
          detail: value,
        });
      } catch (error) {
        results.push({ name, ok: false, detail: String(error && error.message) });
      }
    };

    const waitFor = async (fn, timeoutMs = 2500) => {
      const started = performance.now();
      while (performance.now() - started < timeoutMs) {
        let value = null;
        try {
          value = fn();
        } catch {
          value = null;
        }
        if (value) return value;
        await sleep(16);
      }
      return null;
    };

    const reduced = () =>
      window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
      document.documentElement.dataset.motion === "off" ||
      document.querySelector("#root")?.dataset.motion === "off";

    const setAppMotion = (motion) => {
      document.documentElement.dataset.motion = motion;
      const root = document.querySelector("#root");
      if (root) root.dataset.motion = motion;
    };

    const onError = (event) => errors.push(String(event.message || event.reason || event.error));
    window.addEventListener("error", onError);
    window.addEventListener("unhandledrejection", onError);

    const finish = () => {
      window.removeEventListener("error", onError);
      window.removeEventListener("unhandledrejection", onError);
      const failed = results.filter((result) => !result.ok);
      resolve(
        JSON.stringify(
          {
            passed: results.length - failed.length,
            total: results.length,
            failed: failed.map((result) => result.name),
            results,
          },
          null,
          1,
        ),
      );
    };

    const boot = async () => {
      await waitFor(() => store && document.querySelector(".composer textarea"), 15000);
      check("motion: renderer store is available", () => Boolean(store));
      check("motion: OS reduced-motion launch mode", () => ({
        ok: window.matchMedia("(prefers-reduced-motion: reduce)").matches === expectedOsReduced,
        expected: expectedOsReduced,
        actual: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      }));
      if (!store) return finish();

      const now = Date.now();
      const versions = [
        {
          id: "motion-a1",
          role: "assistant",
          content: "First synthetic motion response.",
          createdAt: now,
          tools: [
            {
              id: "motion-tool-1",
              name: "read_file",
              detail: "synthetic.txt",
              status: "done",
              result: "synthetic result",
            },
          ],
        },
        {
          id: "motion-a2",
          role: "assistant",
          content: "Second synthetic motion response.",
          createdAt: now + 1,
        },
      ];
      versions.forEach((message, index) => {
        message.siblings = versions;
        message.siblingIndex = index;
      });
      const messages = [
        { id: "motion-u1", role: "user", content: "Synthetic motion prompt", createdAt: now - 1 },
        ...versions,
      ];

      store.setState({
        booted: true,
        sessionId: "motion-smoke-session",
        messages,
        streaming: false,
        error: null,
        settingsOpen: false,
        profileOpen: false,
        pluginsOpen: false,
        releaseNotesOpen: false,
        toolsOpen: false,
        paletteOpen: false,
        debugPanel: null,
        approval: null,
        planApproval: null,
        compareOpen: false,
        compare: null,
        feedbackOpen: false,
        feedback: null,
        toast: null,
      });
      setAppMotion("on");
      await sleep(100);

      if (!filter || filter.includes("tokens")) {
        const style = getComputedStyle(document.documentElement);
        const expected = {
          "--motion-feedback": "120ms",
          "--motion-control": "180ms",
          "--motion-panel": "260ms",
          "--motion-overlay": "320ms",
          "--motion-layout": "420ms",
          "--motion-exit-panel": "190ms",
          "--motion-exit-overlay": "240ms",
          "--ease": "cubic-bezier(0.22, 1, 0.36, 1)",
          "--ease-exit": "ease-in",
        };
        const actual = Object.fromEntries(
          Object.keys(expected).map((name) => [name, style.getPropertyValue(name).trim()]),
        );
        const milliseconds = (value) => {
          if (value.endsWith("ms")) return Number.parseFloat(value);
          if (value.endsWith("s")) return Number.parseFloat(value) * 1000;
          return value;
        };
        const canonical = (value) =>
          value
            .replace(/([,(]\s*)\.(\d)/g, (_, prefix, digit) => `${prefix}0.${digit}`)
            .replace(/\s+/g, "");
        const mismatches = Object.fromEntries(
          Object.entries(expected)
            .filter(([name, value]) =>
              name.startsWith("--motion-")
                ? milliseconds(actual[name]) !== milliseconds(value)
                : canonical(actual[name]) !== canonical(value),
            )
            .map(([name, value]) => [name, { expected: value, actual: actual[name] }]),
        );
        check("tokens: semantic motion values are exact", () => ({
          ok: Object.keys(mismatches).length === 0,
          mismatches,
        }));
      }

      const exercise = async (name, selector, open, close) => {
        if (filter && !name.includes(filter)) return;
        try {
          open();
          const panel = await waitFor(() => document.querySelector(selector));
          check(`${name}: enters`, () => ({
            ok: Boolean(panel) && (!reduced() ? panel.dataset.presence === "entering" : panel.dataset.presence === "present"),
            phase: panel && panel.dataset.presence,
          }));
          if (!panel) return;
          const present = await waitFor(
            () => panel.isConnected && panel.dataset.presence === "present" ? panel : null,
          );
          check(`${name}: reaches present`, () => Boolean(present));
          close();
          if (!reduced()) {
            const exiting = await waitFor(
              () => panel.isConnected && panel.dataset.presence === "exiting" ? panel : null,
            );
            check(`${name}: remains mounted mid-exit`, () => Boolean(exiting));
          }
          const gone = await waitFor(() => !document.querySelector(selector));
          check(`${name}: disappears`, () => Boolean(gone));
        } catch (error) {
          check(`${name}: no exception`, () => ({ ok: false, error: String(error && error.message) }));
        }
      };

      const modalCases = [
        [
          "modal settings",
          ".settings-modal",
          () => store.getState().openSettings("Chat"),
          () => store.getState().closeSettings(),
        ],
        [
          "modal profile",
          ".profile-modal",
          () => store.getState().openProfile(),
          () => store.getState().closeProfile(),
        ],
        [
          "modal plugins",
          ".plugins-modal",
          () => store.getState().openPlugins(),
          () => store.getState().closePlugins(),
        ],
        [
          "modal release notes",
          ".release-notes-modal",
          () => store.getState().openReleaseNotes(),
          () => store.getState().closeReleaseNotes(),
        ],
        [
          "modal tool approval",
          ".tool-approval",
          () => store.setState({
            approval: {
              id: "motion-approval",
              tool: "edit_file",
              path: "synthetic.txt",
              action: "edit",
              diff: "--- a/synthetic.txt\n+++ b/synthetic.txt\n@@ -1 +1 @@\n-old\n+new",
              additions: 1,
              deletions: 1,
              synthetic: true,
            },
          }),
          () => store.setState({ approval: null }),
        ],
        [
          "modal plan approval",
          ".plan-approval",
          () => store.setState({
            planApproval: {
              id: "motion-plan",
              task: "Synthetic plan",
              steps: ["Inspect", "Apply", "Verify"],
              synthetic: true,
            },
          }),
          () => store.setState({ planApproval: null }),
        ],
        [
          "modal command palette",
          ".command-palette",
          () => store.getState().openPalette(),
          () => store.getState().closePalette(),
        ],
        [
          "modal compare",
          ".compare-panel",
          () => store.getState().openCompare("motion-a1"),
          () => store.getState().closeCompare(),
        ],
        [
          "modal feedback",
          ".feedback-modal",
          () => store.getState().openFeedback("motion-a1", "down"),
          () => store.getState().closeFeedback(),
        ],
      ];
      for (const entry of modalCases) await exercise(...entry);

      if (!filter || filter.includes("approval escape")) {
        store.setState({
          approval: {
            id: "motion-escape-approval",
            tool: "edit_file",
            path: "synthetic.txt",
            action: "edit",
            diff: "--- a/synthetic.txt\n+++ b/synthetic.txt\n@@ -1 +1 @@\n-old\n+new",
            additions: 1,
            deletions: 1,
            synthetic: true,
          },
        });
        const approvalPanel = await waitFor(() => document.querySelector(".tool-approval"));
        const standing = await waitFor(() =>
          Array.from(approvalPanel.querySelectorAll("button"))
            .find((button) => button.textContent.includes("Always this session")) || null,
        );
        if (!standing) {
          check("approval escape: standing approval control is ready", () => false);
          return finish();
        }
        standing.click();
        const confirmation = await waitFor(() => document.querySelector(".tool-approval-confirm"));
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
        await waitFor(() => !document.querySelector(".tool-approval-confirm"));
        check("approval escape: first Escape cancels standing confirmation", () => ({
          ok: store.getState().approval !== null && !document.querySelector(".tool-approval-confirm"),
        }));
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
        await waitFor(() => store.getState().approval === null);
        check("approval escape: second Escape denies the write gate", () => ({
          ok: store.getState().approval === null,
        }));
        if (!reduced()) {
          const exiting = await waitFor(() =>
            approvalPanel.isConnected && approvalPanel.dataset.presence === "exiting"
              ? approvalPanel
              : null,
          );
          check("approval escape: cached request remains visible through exit", () => ({
            ok: Boolean(exiting) && approvalPanel.textContent.includes("synthetic.txt"),
          }));
        }
        await waitFor(() => !document.querySelector(".tool-approval"));
      }

      if (!filter || filter.includes("reopen")) {
        store.getState().openSettings("Chat");
        const original = await waitFor(() => document.querySelector(".settings-modal"));
        const present = original && await waitFor(() => original.dataset.presence === "present" ? original : null);
        store.getState().closeSettings();
        const exiting = present && !reduced()
          ? await waitFor(() => present.dataset.presence === "exiting" ? present : null)
          : null;
        store.getState().openSettings("Chat");
        const reopened = await waitFor(() => document.querySelector(".settings-modal"));
        check("reopen: settings preserves node identity during exit", () => ({
          ok: reduced() ? Boolean(reopened) : Boolean(exiting && reopened && reopened === exiting && reopened.dataset.presence === "present"),
          sameNode: Boolean(exiting && reopened && reopened === exiting),
          phase: reopened && reopened.dataset.presence,
        }));
        store.getState().closeSettings();
        await waitFor(() => !document.querySelector(".settings-modal"));
      }

      if (!filter || filter.includes("stack")) {
        store.getState().openSettings("Chat");
        await waitFor(() => document.querySelector(".settings-modal"));
        store.getState().openProfile();
        await waitFor(() => document.querySelector(".profile-modal"));
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
        await waitFor(() => !document.querySelector(".profile-modal"));
        check("stack: Escape closes only the top overlay", () => ({
          ok: store.getState().settingsOpen === true && store.getState().profileOpen === false,
          settingsOpen: store.getState().settingsOpen,
          profileOpen: store.getState().profileOpen,
        }));
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
        await waitFor(() => !document.querySelector(".settings-modal"));
      }

      if (!filter || filter.includes("focus")) {
        const returnTarget = document.querySelector(".composer textarea");
        returnTarget.focus();
        store.getState().openSettings("Chat");
        const panel = await waitFor(() => document.querySelector(".settings-modal"));
        const first = panel && await waitFor(() => {
          const target = panel.querySelector("button, [href], input, select, textarea, [tabindex]:not([tabindex='-1'])");
          return target && document.activeElement === target ? target : null;
        });
        check("focus: initial focus enters the top dialog", () => Boolean(first));
        const focusable = panel
          ? Array.from(panel.querySelectorAll("button, [href], input, select, textarea, [tabindex]:not([tabindex='-1'])"))
              .filter((element) => !element.hasAttribute("disabled"))
          : [];
        const last = focusable[focusable.length - 1];
        if (first && last) {
          first.focus();
          first.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", shiftKey: true, bubbles: true, cancelable: true }));
          check("focus: Shift+Tab wraps to the last control", () => document.activeElement === last);
          last.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
          check("focus: Tab wraps to the first control", () => document.activeElement === first);
        } else {
          check("focus: dialog has focusable controls", () => ({ ok: false, count: focusable.length }));
        }
        check("focus: root is inert while modal", () => document.querySelector("#root").inert === true);
        store.getState().closeSettings();
        await waitFor(() => !document.querySelector(".settings-modal"));
        check("focus: focus returns after final unmount", () => document.activeElement === returnTarget);
        check("focus: root inertness is released", () => document.querySelector("#root").inert === false);
      }

      const nonModalCases = [
        [
          "nonmodal tools",
          ".tools-sheet",
          () => store.getState().openTools(),
          () => store.getState().closeTools(),
        ],
        [
          "nonmodal context",
          ".ctx-panel",
          () => document.querySelector(".ctx-trigger").click(),
          () => document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })),
        ],
        [
          "nonmodal debug",
          ".debug-panel",
          () => store.setState({ debugPanel: { title: "Motion", body: "Synthetic debug body" } }),
          () => store.getState().closeDebugPanel(),
        ],
      ];
      for (const entry of nonModalCases) {
        await exercise(...entry);
        if (!filter || entry[0].includes(filter)) {
          entry[2]();
          const panel = await waitFor(() => document.querySelector(entry[1]));
          check(`${entry[0]}: no modal containment`, () => ({
            ok: Boolean(panel) && panel.getAttribute("aria-modal") !== "true" && document.querySelector("#root").inert === false,
            inert: document.querySelector("#root").inert,
          }));
          entry[3]();
          await waitFor(() => !document.querySelector(entry[1]));
        }
      }

      if (!filter || filter.includes("picker")) {
        const previousDraft = store.getState().draft;
        const trigger = document.querySelector('.composer-bar .bar-btn[title="Add to prompt"]');
        check("picker: trigger is available", () => Boolean(trigger));
        if (trigger) {
          trigger.click();
          const menu = await waitFor(() => document.querySelector(".popover"));
          check("picker: menu enters with presence", () => ({
            ok: Boolean(menu) && (!reduced() ? menu.dataset.presence === "entering" : menu.dataset.presence === "present"),
            phase: menu && menu.dataset.presence,
          }));
          if (menu) {
            const present = await waitFor(() => menu.dataset.presence === "present" ? menu : null);
            check("picker: menu reaches present", () => Boolean(present));
            const first = await waitFor(() => {
              const item = menu.querySelector(".popover-item:not(:disabled)");
              return item && document.activeElement === item ? item : null;
            });
            check("picker: keyboard focus moves into the menu", () => Boolean(first));
            const items = Array.from(menu.querySelectorAll(".popover-item:not(:disabled)"));
            if (first && items.length > 1) {
              first.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
              check("picker: ArrowDown focuses the next item", () => document.activeElement === items[1]);
              first.focus();
              first.dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }));
              check("picker: End focuses the last item", () => document.activeElement === items[items.length - 1]);
              items[items.length - 1].dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
              check("picker: ArrowDown wraps to the first item", () => document.activeElement === first);
              first.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true, cancelable: true }));
              check("picker: ArrowUp wraps to the last item", () => document.activeElement === items[items.length - 1]);
              items[items.length - 1].dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }));
              check("picker: Home focuses the first item", () => document.activeElement === first);
            } else {
              check("picker: menu has multiple enabled items", () => ({ ok: false, count: items.length }));
            }
            menu.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
            const escaped = await waitFor(() => !document.querySelector(".popover"));
            check("picker: Escape closes the menu and returns trigger focus", () => ({
              ok: Boolean(escaped) && document.activeElement === trigger,
            }));

            trigger.click();
            const reopened = await waitFor(() => document.querySelector(".popover"));
            const code = reopened && Array.from(reopened.querySelectorAll(".popover-item"))
              .find((item) => /Code block/.test(item.textContent || ""));
            if (code) {
              await waitFor(() => reopened.dataset.presence === "present");
              code.focus();
              await window.dizel.smokeNativeEnter();
              const selected = await waitFor(
                () => !document.querySelector(".popover") && store.getState().draft.includes("```"),
              );
              check("picker: native Enter activates the focused item", () => ({
                ok: Boolean(selected) && store.getState().draft.includes("```"),
              }));
            } else {
              check("picker: code block selection is available", () => ({ ok: false }));
            }
            trigger.click();
            const closingMenu = await waitFor(() => document.querySelector(".popover"));
            await waitFor(() => closingMenu?.dataset.presence === "present");
            trigger.click();
            if (!reduced()) {
              const exiting = await waitFor(() => closingMenu.isConnected && closingMenu.dataset.presence === "exiting" ? closingMenu : null);
              check("picker: menu remains mounted mid-exit", () => Boolean(exiting));
            }
            const gone = await waitFor(() => !document.querySelector(".popover"));
            check("picker: menu disappears and root stays active", () => ({
              ok: Boolean(gone) && document.querySelector("#root").inert === false,
            }));
          }
        }
        store.getState().setDraft(previousDraft);
      }

      if (!filter || filter.includes("picker hover")) {
        const trigger = document.querySelector('.composer-bar .bar-chip[title="Response mode"]');
        check("picker hover: mode trigger is available", () => Boolean(trigger));
        if (trigger) {
          trigger.click();
          const menu = await waitFor(() => document.querySelector(".popover"));
          const arrow = menu && menu.querySelector('[aria-label="Thinking effort"]');
          if (arrow) {
            await waitFor(() => menu.dataset.presence === "present");
            arrow.dispatchEvent(new MouseEvent("mouseover", { bubbles: true, relatedTarget: null }));
            const effort = await waitFor(() => document.querySelector('.effort-panel[aria-label="Thinking effort"]'));
            check("picker hover: effort panel opens from its row", () => Boolean(effort));
            if (effort) {
              await waitFor(() => effort.dataset.presence === "present");
              arrow.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: effort }));
              effort.dispatchEvent(new MouseEvent("mouseover", { bubbles: true, relatedTarget: arrow }));
              await sleep(220);
              check("picker hover: 150ms close grace survives row-to-panel movement", () => ({
                ok: effort.isConnected && effort.dataset.presence === "present",
              }));
              effort.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body }));
              if (!reduced()) {
                const exiting = await waitFor(() => effort.isConnected && effort.dataset.presence === "exiting" ? effort : null);
                check("picker hover: effort panel remains mounted mid-exit", () => Boolean(exiting));
              }
              const gone = await waitFor(() => !document.querySelector(".effort-panel"));
              check("picker hover: effort panel closes after the grace period", () => Boolean(gone));
            }
          } else {
            check("picker hover: effort control is available", () => ({ ok: false }));
          }
          menu?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
          await waitFor(() => !document.querySelector(".popover"));
        }
      }

      if (!filter || filter.includes("session menu")) {
        const previous = store.getState();
        const fixture = {
          id: "motion-session-row",
          title: "Synthetic motion chat",
          created: new Date(now).toISOString(),
          preview: "Synthetic session menu fixture",
          pinned: false,
          archived: false,
          tags: [],
        };
        let deleteCalls = 0;
        store.setState({
          booted: true,
          sessions: [fixture],
          sessionId: fixture.id,
          sidebarCollapsed: false,
          showRecent: true,
          workspaceView: null,
          removeSession: async (id) => {
            if (id === fixture.id) deleteCalls += 1;
          },
        });
        const label = await waitFor(() => document.querySelector('.sb-row-label[title="Synthetic motion chat"]'));
        const row = label?.closest(".sb-row");
        const more = row?.querySelector(".row-act");
        check("session menu: synthetic row is available", () => Boolean(row && more));
        if (row && more) {
          more.click();
          const menu = await waitFor(() => document.querySelector(".row-menu"));
          check("session menu: menu enters with presence", () => ({
            ok: Boolean(menu) && (!reduced() ? menu.dataset.presence === "entering" : menu.dataset.presence === "present"),
            phase: menu && menu.dataset.presence,
          }));
          if (menu) {
            await waitFor(() => menu.dataset.presence === "present");
            const first = await waitFor(() => {
              const item = menu.querySelector(".row-menu-item");
              return item && document.activeElement === item ? item : null;
            });
            const items = Array.from(menu.querySelectorAll(".row-menu-item"));
            check("session menu: initial focus enters the first item", () => Boolean(first));
            if (first && items.length > 1) {
              first.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
              check("session menu: ArrowDown focuses the next item", () => document.activeElement === items[1]);
              first.focus();
              first.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true, cancelable: true }));
              check("session menu: ArrowUp wraps to the last item", () => document.activeElement === items[items.length - 1]);
            }
            menu.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
            const escaped = await waitFor(() => !document.querySelector(".row-menu"));
            check("session menu: Escape closes and returns More focus", () => ({
              ok: Boolean(escaped) && document.activeElement === more,
            }));

            more.click();
            const deleteMenu = await waitFor(() => document.querySelector(".row-menu"));
            await waitFor(() => deleteMenu?.dataset.presence === "present");
            const deleteItem = Array.from(deleteMenu.querySelectorAll(".row-menu-item"))
              .find((item) => item.textContent.trim() === "Delete");
            deleteItem?.click();
            const armed = await waitFor(() => Array.from(document.querySelectorAll(".row-menu-item"))
              .some((item) => /Click again to delete/.test(item.textContent || "")));
            check("session menu: first Delete click only arms confirmation", () => ({
              ok: Boolean(armed) && deleteCalls === 0,
            }));
            const confirmItem = Array.from(document.querySelectorAll(".row-menu-item"))
              .find((item) => /Click again to delete/.test(item.textContent || ""));
            confirmItem?.click();
            const deleted = await waitFor(() => deleteCalls === 1);
            check("session menu: second Delete click invokes removal once", () => Boolean(deleted));
            if (!reduced()) {
              const exiting = await waitFor(() => deleteMenu.isConnected && deleteMenu.dataset.presence === "exiting" ? deleteMenu : null);
              check("session menu: destructive close remains mounted mid-exit", () => ({
                ok: Boolean(exiting) && getComputedStyle(exiting).pointerEvents === "none",
              }));
            }
            await waitFor(() => !document.querySelector(".row-menu"));

            more.click();
            const renameMenu = await waitFor(() => document.querySelector(".row-menu"));
            await waitFor(() => renameMenu?.dataset.presence === "present");
            Array.from(renameMenu.querySelectorAll(".row-menu-item"))
              .find((item) => item.textContent.trim() === "Rename")?.click();
            const renameInput = await waitFor(() => document.querySelector(".sb-row-input"));
            check("session menu: Rename opens the inline editor", () => Boolean(renameInput));
            if (!reduced()) {
              const exiting = await waitFor(() => renameMenu.isConnected && renameMenu.dataset.presence === "exiting" ? renameMenu : null);
              check("session menu: Rename retains the exiting menu", () => Boolean(exiting));
            }
            await waitFor(() => !document.querySelector(".row-menu"));
            renameInput?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
            await waitFor(() => !document.querySelector(".sb-row-input"));

            row.querySelector(".row-act")?.click();
            const tagsMenu = await waitFor(() => document.querySelector(".row-menu"));
            await waitFor(() => tagsMenu?.dataset.presence === "present");
            Array.from(tagsMenu.querySelectorAll(".row-menu-item"))
              .find((item) => /Add tags/.test(item.textContent || ""))?.click();
            const tagInput = await waitFor(() => document.querySelector(".sb-row-input"));
            check("session menu: Tags opens the inline editor", () => Boolean(tagInput));
            if (!reduced()) {
              const exiting = await waitFor(() => tagsMenu.isConnected && tagsMenu.dataset.presence === "exiting" ? tagsMenu : null);
              check("session menu: Tags retains the exiting menu", () => Boolean(exiting));
            }
            await waitFor(() => !document.querySelector(".row-menu"));
            tagInput?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
            await waitFor(() => !document.querySelector(".sb-row-input"));
          }
        }
        store.setState({
          sessions: previous.sessions,
          sessionId: previous.sessionId,
          sidebarCollapsed: previous.sidebarCollapsed,
          showRecent: previous.showRecent,
          workspaceView: previous.workspaceView,
          removeSession: previous.removeSession,
        });
      }

      if (!filter || filter.includes("content swap")) {
        setAppMotion("on");
        store.getState().openSettings("Chat");
        await waitFor(() => document.querySelector(".set-content"));
        await waitFor(() => document.querySelector(".settings-modal")?.dataset.presence === "present");
        const appearance = Array.from(document.querySelectorAll(".set-nav button"))
          .find((button) => /Appearance/i.test(button.textContent || ""));
        appearance?.click();
        await sleep(30);
        const swap = document.querySelector(".set-content .content-swap");
        check("content swap: Settings tab animates transform and opacity", () => ({
          ok: Boolean(swap) && (reduced()
            ? swap.getAnimations().length === 0
            : swap.getAnimations().length === 1 &&
              swap.getAnimations()[0].effect.getKeyframes().some((frame) => frame.transform !== undefined) &&
              swap.getAnimations()[0].effect.getKeyframes().some((frame) => frame.opacity !== undefined)),
        }));
        setAppMotion("off");
        await sleep(30);
        const chat = Array.from(document.querySelectorAll(".set-nav button"))
          .find((button) => /^Chat$/i.test((button.textContent || "").trim()));
        chat?.click();
        await sleep(50);
        check("content swap: reduced motion starts no animation", () => ({
          ok: Boolean(document.querySelector(".set-content .content-swap")) &&
            document.querySelector(".set-content .content-swap").getAnimations().length === 0,
        }));
        store.getState().closeSettings();
        await waitFor(() => !document.querySelector(".settings-modal"));
        setAppMotion("on");
      }

      if (!filter || filter.includes("loader")) {
        const previousBooted = store.getState().booted;
        const previousMessages = store.getState().messages;
        store.setState({ booted: false, messages: [] });
        const spinner = await waitFor(() => document.querySelector(".loader-spinner"));
        check("loader: animated spinner is available", () => Boolean(spinner));
        setAppMotion("off");
        await waitFor(() => document.querySelector(".loader.is-static"));
        check("loader: app motion-off disables spinner and track animation", () => {
          const root = document.querySelector(".loader.is-static");
          return Boolean(root) && Array.from(root.querySelectorAll(".loader-spinner, .loader-track span"))
            .every((node) => getComputedStyle(node).animationName === "none");
        });
        store.setState({ booted: previousBooted, messages: previousMessages });
        setAppMotion("on");
        await waitFor(() => !document.querySelector(".loader"));
      }

      if (!filter || filter.includes("skeleton")) {
        const previousBooted = store.getState().booted;
        store.setState({ booted: false });
        await waitFor(() => document.querySelector(".skel"));
        setAppMotion("off");
        await waitFor(() => document.querySelector(".skel.is-static"));
        check("skeleton: app motion-off disables shimmer", () => {
          const nodes = Array.from(document.querySelectorAll(".skel.is-static"));
          return nodes.length > 0 && nodes.every((node) => getComputedStyle(node).animationName === "none");
        });
        store.setState({ booted: previousBooted });
        setAppMotion("on");
      }

      if (!filter || filter.includes("secondary") || filter.includes("prompt gem")) {
        const previousPrompts = store.getState().prompts;
        const previousWorkspace = store.getState().workspaceView;
        setAppMotion("on");
        store.setState({ workspaceView: null });
        await waitFor(() => !document.querySelector(".subsidebar"));

        if (!filter || filter.includes("secondary")) {
          store.getState().openWorkspace("Library");
          const rail = await waitFor(() => document.querySelector(".subsidebar"));
          check("secondary: workspace enters with presence", () => ({
            ok: Boolean(rail) && (!reduced() ? rail.dataset.presence === "entering" : rail.dataset.presence === "present"),
            phase: rail && rail.dataset.presence,
          }));
          if (rail) {
            await waitFor(() => rail.dataset.presence === "present");
            const body = await waitFor(() => document.querySelector(".sub-body.content-swap"));
            store.getState().openWorkspace("Image");
            await waitFor(() => body && body.dataset.swapKey === "Image");
            check("secondary: changing views retains rail and swaps content", () => ({
              ok: Boolean(rail.isConnected && body.isConnected) &&
                body.dataset.swapKey === "Image" &&
                (reduced() ? body.getAnimations().length === 0 : body.getAnimations().length === 1),
              key: body.dataset.swapKey,
              animations: body.getAnimations().length,
            }));
            store.getState().closeWorkspace();
            if (!reduced()) {
              const exiting = await waitFor(() => rail.isConnected && rail.dataset.presence === "exiting" ? rail : null);
              check("secondary: workspace remains mounted mid-exit", () => Boolean(exiting));
            }
            await waitFor(() => !document.querySelector(".subsidebar"));
            check("secondary: workspace disappears", () => true);
          }
        }

        if (!filter || filter.includes("prompt gem")) {
          store.setState({
            workspaceView: "Library",
            prompts: [{ id: "motion-gem", title: "Synthetic prompt", body: "Keep this mounted until exit finishes." }],
          });
          const findGem = () => Array.from(document.querySelectorAll(".prompt-gem"))
            .find((node) => /Synthetic prompt/.test(node.textContent || "")) || null;
          const gem = await waitFor(findGem);
          check("prompt gem: fixture is available", () => Boolean(gem));
          if (gem) {
            await waitFor(() => gem.dataset.presence === "present");
            gem.querySelector('button[aria-label="Delete Synthetic prompt"]')?.click();
            if (!reduced()) {
              const exiting = await waitFor(() => gem.isConnected && gem.dataset.presence === "exiting" ? gem : null);
              check("prompt gem: removal remains mounted mid-exit", () => Boolean(exiting));
            }
            await waitFor(() => !findGem());
            check("prompt gem: removal unmounts after presence", () =>
              !store.getState().prompts.some((prompt) => prompt.id === "motion-gem"));
          }
        }

        store.setState({ prompts: previousPrompts, workspaceView: previousWorkspace });
        setAppMotion("on");
      }

      if (!filter || filter.includes("app motion-off")) {
        setAppMotion("off");
        await sleep(30);
        const started = performance.now();
        store.getState().openSettings("Chat");
        const panel = await waitFor(() => document.querySelector(".settings-modal"));
        check("app motion-off: panel is present without entrance delay", () => ({
          ok: Boolean(panel) && panel.dataset.presence === "present",
          phase: panel && panel.dataset.presence,
        }));
        store.getState().closeSettings();
        const gone = await waitFor(() => !document.querySelector(".settings-modal"), 150);
        check("app motion-off: panel unmounts without exit delay", () => ({
          ok: Boolean(gone) && performance.now() - started < 150,
          elapsedMs: Math.round(performance.now() - started),
        }));
        setAppMotion("on");
        await sleep(400);
      }

      if (!filter || filter.includes("dots")) {
        setAppMotion("on");
        await sleep(50);
        const dotsNow = Date.now();
        store.setState({
          messages: [
            { id: "dots-u", role: "user", content: "Show thinking", createdAt: dotsNow },
            { id: "dots-a", role: "assistant", content: "", createdAt: dotsNow + 1, holdMs: 8000 },
          ],
          streaming: false,
        });
        await waitFor(() => document.querySelector(".tri-dots, .tri-dots-static"), 4000);
        if (!expectedOsReduced) {
          const lottie = await waitFor(() => document.querySelector(".tri-dots svg"), 4000);
          check("dots: animated mode mounts Lottie SVG", () => Boolean(lottie));
          setAppMotion("off");
          const staticDots = await waitFor(() => document.querySelector(".tri-dots-static"), 150);
          check("dots: preference change immediately selects static rendering", () => ({
            ok: Boolean(staticDots) && staticDots.querySelectorAll("i").length === 3 && !document.querySelector(".tri-dots svg"),
            count: staticDots ? staticDots.querySelectorAll("i").length : 0,
          }));
          setAppMotion("on");
          const restored = await waitFor(() => document.querySelector(".tri-dots svg"), 4000);
          check("dots: preference change remounts animated rendering", () => Boolean(restored));
        } else {
          const staticDots = await waitFor(() => document.querySelector(".tri-dots-static"), 150);
          check("dots: OS reduced motion uses three static dots", () => ({
            ok: Boolean(staticDots) && staticDots.querySelectorAll("i").length === 3 && !document.querySelector(".tri-dots svg, .tri-dots canvas"),
          }));
        }
        store.setState({ messages, streaming: false });
        await sleep(100);
      }

      if (!filter || filter.includes("scroll")) {
        const longMessages = Array.from({ length: 24 }, (_, index) => ({
          id: `scroll-${index}`,
          role: index % 2 === 0 ? "user" : "assistant",
          content: `Synthetic scroll motion response ${index}`,
          createdAt: now + index,
        }));
        store.setState({ messages: longMessages, streaming: false });
        await waitFor(() => document.querySelector(".stream"));
        setAppMotion("off");
        await sleep(30);
        const calls = [];
        const originalInto = Element.prototype.scrollIntoView;
        const originalScrollTo = Element.prototype.scrollTo;
        Element.prototype.scrollIntoView = function (options) {
          calls.push({ kind: "into", behavior: options && options.behavior });
        };
        Element.prototype.scrollTo = function (options) {
          calls.push({ kind: "to", behavior: options && options.behavior });
        };
        try {
          window.dispatchEvent(new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true }));
          const input = await waitFor(() => document.querySelector(".find-bar input"));
          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
          setter.call(input, "motion");
          input.dispatchEvent(new Event("input", { bubbles: true }));
          await sleep(50);
          const next = document.querySelectorAll(".find-btn")[1];
          next.click();
          await sleep(50);
          const stream = document.querySelector(".stream");
          stream.scrollTop = 0;
          stream.dispatchEvent(new Event("scroll", { bubbles: true }));
          const latest = await waitFor(() => document.querySelector(".jump-btn"));
          latest.click();
          await sleep(50);
          check("scroll: reduced motion uses behavior auto for both paths", () => ({
            ok: calls.some((call) => call.kind === "into" && call.behavior === "auto") &&
              calls.some((call) => call.kind === "to" && call.behavior === "auto"),
            calls,
          }));
          document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
        } finally {
          Element.prototype.scrollIntoView = originalInto;
          Element.prototype.scrollTo = originalScrollTo;
        }
        setAppMotion("on");
        store.setState({ messages, streaming: false });
        await sleep(100);
      }

      if (!filter || filter.includes("composer drawer")) {
        const textarea = document.querySelector(".composer textarea");
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
        setter.call(textarea, "/");
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
        const drawer = await waitFor(() => document.querySelector(".command-drawer"));
        check("composer drawer: enters", () => ({
          ok: Boolean(drawer) && (!reduced() ? drawer.dataset.presence === "entering" : drawer.dataset.presence === "present"),
          phase: drawer && drawer.dataset.presence,
        }));
        if (drawer) {
          await waitFor(() => drawer.dataset.presence === "present" ? drawer : null);
          textarea.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
          if (!reduced()) {
            const exiting = await waitFor(() => drawer.isConnected && drawer.dataset.presence === "exiting" ? drawer : null);
            check("composer drawer: remains mounted mid-exit", () => Boolean(exiting));
          }
          const gone = await waitFor(() => !document.querySelector(".command-drawer"));
          check("composer drawer: disappears", () => Boolean(gone));
        }
        store.getState().setDraft("");
        await sleep(50);
      }

      if (!filter || filter.includes("flip")) {
        setAppMotion("off");
        await sleep(30);
        store.setState({ messages: [], streaming: false });
        await waitFor(() => document.querySelector(".welcome-composer .composer"));
        store.setState({ messages, streaming: false });
        const composer = await waitFor(() => document.querySelector(".app-body .composer"));
        await sleep(80);
        check("flip: app motion-off applies no inverse transform", () => ({
          ok: Boolean(composer) && !composer.style.transform && !composer.style.transition,
          transform: composer && composer.style.transform,
          transition: composer && composer.style.transition,
        }));
        setAppMotion("on");
        await sleep(450);
      }

      if (!filter || filter.includes("toast")) {
        store.setState({ toast: null });
        await waitFor(() => !document.querySelector(".toast"));
        store.getState().notify("Identical synthetic motion toast");
        const first = await waitFor(() => document.querySelector(".toast"));
        store.getState().notify("Identical synthetic motion toast");
        await sleep(50);
        check("toast: identical replacement retains DOM identity", () => ({
          ok: Boolean(first && first.isConnected && document.querySelector(".toast") === first),
          sameNode: Boolean(first && document.querySelector(".toast") === first),
        }));
        store.setState({ toast: null });
        await waitFor(() => !document.querySelector(".toast"));
      }

      if (!filter || filter.includes("streaming")) {
        store.setState({ messages, streaming: true });
        const messageNode = await waitFor(() => document.querySelector('[data-mid="motion-a1"]'));
        const toolNode = await waitFor(() => document.querySelector(".tool-entry"));
        const updated = messages.map((message) =>
          message.id === "motion-a1"
            ? { ...message, content: "First synthetic motion response with a streamed suffix." }
            : message,
        );
        store.setState({ messages: updated, streaming: true });
        await sleep(250);
        check("streaming: message node identity is stable", () => ({
          ok: Boolean(messageNode && document.querySelector('[data-mid="motion-a1"]') === messageNode),
        }));
        check("streaming: tool node identity is stable", () => ({
          ok: Boolean(toolNode && document.querySelector(".tool-entry") === toolNode),
        }));
        check("streaming: message root is not reanimated", () => ({
          ok: Boolean(messageNode && messageNode.getAnimations().length === 0),
          animations: messageNode ? messageNode.getAnimations().length : -1,
        }));
        store.setState({ messages, streaming: false });
      }

      if (!filter || filter.includes("store compare")) {
        store.getState().openCompare("motion-a1");
        const snapshot = store.getState().compare;
        check("store compare: opening snapshots siblings and index", () => ({
          ok: Boolean(snapshot && snapshot.messageId === "motion-a1" && snapshot.currentIndex === 0 && snapshot.versions.length === 2),
        }));
        store.getState().closeCompare();
        check("store compare: close retains content for exit", () => ({
          ok: store.getState().compareOpen === false && Boolean(store.getState().compare),
        }));
        store.getState().openCompare("motion-a2");
        check("store compare: reopening refreshes the selected index", () => ({
          ok: store.getState().compareOpen === true && store.getState().compare.currentIndex === 1,
        }));
        store.getState().closeCompare();
        await waitFor(() => !document.querySelector(".compare-panel"));
      }

      if (!filter || filter.includes("presence")) {
        setAppMotion("on");
        await sleep(250);
        const started = [];
        const listen = (event) => {
          const node = event.target;
          if (node instanceof Element && node.classList.contains("overlay-panel")) {
            started.push(event.propertyName);
          }
        };
        document.addEventListener("transitionstart", listen, true);
        const openedAt = performance.now();
        store.getState().openSettings("Appearance");
        let visibleMs = null;
        for (let i = 0; i < 40; i += 1) {
          const panel = document.querySelector(".overlay-panel");
          if (panel && getComputedStyle(panel).opacity === "1") {
            visibleMs = performance.now() - openedAt;
            break;
          }
          await sleep(20);
        }
        document.removeEventListener("transitionstart", listen, true);
        check("motion: an overlay is visible without a dead delay", () => ({
          ok: visibleMs !== null && visibleMs < 520,
          ms: visibleMs === null ? null : Math.round(visibleMs),
        }));
        store.getState().closeSettings();
        await sleep(300);
        const opacity = started.filter((name) => name === "opacity").length;
        const transform = started.filter((name) => name === "transform").length;
        check("motion: an overlay transitions in once, not twice", () => ({
          ok: opacity === 1 && transform === 1,
          opacity,
          transform,
        }));

        // If transitionend is missed (busy renderer, replacing node), the
        // fallback must still unmount the backdrop.
        store.getState().openSettings("Chat");
        await sleep(700);
        const stuckPanel = document.querySelector(".overlay-panel");
        if (stuckPanel) stuckPanel.style.transitionDuration = "10s";
        store.getState().closeSettings();
        await sleep(750);
        check("motion: a missed transitionend cannot strand the backdrop", () => ({
          ok:
            !document.querySelector(".overlay-backdrop") &&
            !document.querySelector(".overlay-panel"),
          backdrops: document.querySelectorAll(".overlay-backdrop").length,
        }));
        if (stuckPanel) stuckPanel.style.transitionDuration = "";

        // Panels that set their own transition-duration later in the sheet used
        // to re-enable the transition into the hidden pose, so they slid out
        // and then in — two animations for one open.
        const artStarted = [];
        const artListen = (event) => {
          const node = event.target;
          if (node instanceof Element && node.classList.contains("art-panel")) {
            artStarted.push(event.propertyName);
          }
        };
        store.setState({ artifactsOpen: false });
        await sleep(250);
        document.addEventListener("transitionstart", artListen, true);
        store.getState().openArtifacts();
        await sleep(750);
        document.removeEventListener("transitionstart", artListen, true);
        const artOpacity = artStarted.filter((name) => name === "opacity").length;
        const artTransform = artStarted.filter((name) => name === "transform").length;
        check("motion: the artifacts rail enters once", () => ({
          ok: artOpacity === 1 && artTransform === 1,
          artOpacity,
          artTransform,
        }));
        store.setState({ artifactsOpen: false });
        await sleep(250);
      }

      if (!filter || filter.includes("js animations")) {
        setAppMotion("off");
        await sleep(250);
        check("motion: off flag reaches both html and root", () => ({
          ok:
            document.documentElement.dataset.motion === "off" &&
            document.querySelector("#root")?.dataset.motion === "off",
          html: document.documentElement.dataset.motion,
          root: document.querySelector("#root")?.dataset.motion,
        }));

        // ThinkingDots swaps Lottie for a static glyph row when motion is off.
        store.setState({
          streaming: true,
          messages: [
            ...store.getState().messages,
            {
              id: "motion-thinking",
              role: "assistant",
              content: "",
              streaming: true,
              createdAt: Date.now(),
            },
          ],
        });
        await sleep(400);
        check("motion: thinking dots are static with motion off", () => ({
          ok:
            Boolean(document.querySelector(".tri-dots-static")) &&
            !document.querySelector(".tri-dots"),
          static: Boolean(document.querySelector(".tri-dots-static")),
          lottie: Boolean(document.querySelector(".tri-dots")),
        }));
        // applyPrefs writes both nodes; the hook must honour either one alone.
        const rootNode = document.querySelector("#root");
        if (rootNode) rootNode.dataset.motion = "on";
        await sleep(260);
        check("motion: an html-only off flag still reaches components", () => ({
          ok:
            Boolean(document.querySelector(".tri-dots-static")) &&
            !document.querySelector(".tri-dots"),
          html: document.documentElement.dataset.motion,
          root: rootNode ? rootNode.dataset.motion : null,
        }));
        if (rootNode) rootNode.dataset.motion = "off";
        await sleep(120);

        store.setState({
          streaming: false,
          messages: store.getState().messages.filter((message) => message.id !== "motion-thinking"),
        });

        // The RAF text reveal must snap rather than type out character by character.
        const longText = "z".repeat(600);
        const prior = store.getState();
        store.setState({
          streaming: true,
          messages: [
            ...prior.messages,
            {
              id: "motion-stream",
              role: "assistant",
              content: longText,
              streaming: true,
              createdAt: Date.now(),
            },
          ],
        });
        await sleep(320);
        check("motion: streamed text snaps with motion off", () => ({
          ok: document.body.innerText.includes("z".repeat(300)),
        }));
        store.setState({
          streaming: false,
          messages: store.getState().messages.filter((message) => message.id !== "motion-stream"),
        });

        setAppMotion("on");
        await sleep(150);
      }

      if (!filter || filter.includes("store feedback")) {
        store.getState().openFeedback("motion-a1", "down");
        const snapshot = store.getState().feedback;
        check("store feedback: opening captures persistence context", () => ({
          ok: Boolean(snapshot && snapshot.messageId === "motion-a1" && snapshot.turn === 0 && snapshot.rating === "down" && snapshot.sessionId === "motion-smoke-session"),
        }));
        store.getState().setFeedbackDraft(["Incorrect"], "Synthetic draft note");
        store.getState().closeFeedback();
        store.getState().openFeedback("motion-a1", "down");
        check("store feedback: close and reopen preserve the draft", () => ({
          ok: store.getState().feedback.reasons[0] === "Incorrect" && store.getState().feedback.note === "Synthetic draft note",
        }));
        store.getState().closeFeedback();
        await waitFor(() => !document.querySelector(".feedback-modal"));
      }

      if (!filter || filter.includes("runtime")) {
        check("motion runtime: no renderer errors", () => ({ ok: errors.length === 0, errors: errors.slice(0, 5) }));
      }
      finish();
    };

    boot().catch((error) => resolve(JSON.stringify({ fatal: String(error && error.stack ? error.stack : error) })));
  });
})();
