import { useEffect, useState } from "react";

import { Icon } from "../Icon";
import { Picker } from "../Picker";
import { gitStatus } from "../../services/api";
import { useAgent } from "../../store/agentStore";
import type { GitStatusPayload } from "../../services/api";

function repoName(root: string): string {
  return root.split(/[\\/]/).filter(Boolean).pop() ?? "Repository";
}

/**
 * The checkout the Agent is pointed at. It reports the real branch, so a
 * detached HEAD or a non-repo folder never masquerades as "main".
 */
export function AgentGit({ root }: { root: string }) {
  const chooseWorkspace = useAgent((state) => state.chooseWorkspace);
  const [status, setStatus] = useState<GitStatusPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setStatus(null);
    gitStatus(root)
      .then((next) => {
        if (!cancelled) setStatus(next);
      })
      .catch(() => {
        if (!cancelled) {
          setStatus({
            available: false,
            branch: "",
            root: "",
            files: [],
            error: "Could not read the repository.",
          });
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [root]);

  const available = Boolean(status?.available);
  const branch = status?.branch || (loading ? "Checking…" : "Connect repo");
  const changed = status?.files.length ?? 0;
  const repo = status?.root || root;
  const title = available
    ? `${branch} · ${changed === 0 ? "clean" : `${changed} changed`}`
    : "Choose a git repository folder";

  const choose = async () => {
    try {
      await chooseWorkspace();
    } finally {
      setOpen(false);
    }
  };

  return (
    <div className="ag-git-picker">
      <Picker
        open={open}
        onOpenChange={setOpen}
        placement="down"
        triggerClassName={"ag-git-trigger" + (available ? "" : " is-muted")}
        triggerTitle={title}
        triggerDataCapability="git.branch"
        label={
          <>
            <Icon name="gitBranch" size={14} />
            <span className="ag-git-branch-name">{branch}</span>
            {available && changed > 0 && (
              <span className="ag-git-dirty" aria-label={`${changed} changed files`} />
            )}
            <Icon name="chevronDown" size={11} className="ag-git-caret" />
          </>
        }
      >
        <div className="ag-git-title" role="presentation">
          Local checkout
        </div>
        {available ? (
          <>
            <button
              type="button"
              role="menuitem"
              className="popover-item ag-git-repo"
              onClick={() => {
                setOpen(false);
                void window.dizel?.openPath(repo);
              }}
            >
              <span className="ag-git-repo-icon" aria-hidden="true">
                <Icon name="folder" size={15} />
              </span>
              <span className="ag-git-repo-copy">
                <strong>{repoName(repo)}</strong>
                <small>{repo}</small>
              </span>
              <Icon name="chevronRight" size={12} />
            </button>
            <div className="ag-git-facts">
              <div>
                <span>Branch</span>
                <strong>{status?.branch || "Detached"}</strong>
              </div>
              <div>
                <span>Working tree</span>
                <strong className={changed > 0 ? "is-dirty" : ""}>
                  {changed === 0
                    ? "Clean"
                    : `${changed} file${changed === 1 ? "" : "s"} changed`}
                </strong>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="ag-git-empty">
              <Icon name="gitBranch" size={16} />
              <p>
                <strong>{loading ? "Checking the checkout…" : "No repository"}</strong>
                <span>
                  {loading
                    ? "Looking for the branch this folder is on."
                    : "This folder is not a git checkout. Pick a repository folder to show its branch here."}
                </span>
              </p>
            </div>
            <button
              type="button"
              role="menuitem"
              className="popover-item ag-git-choose"
              onClick={() => void choose()}
            >
              <span className="popover-item-main">
                <Icon name="folder" size={14} /> Choose a repository folder
              </span>
            </button>
          </>
        )}
      </Picker>
    </div>
  );
}
