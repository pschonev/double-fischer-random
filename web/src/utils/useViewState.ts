import { useCallback, useEffect, useRef, useState } from "react";
import { parseView, type ViewState, writeView } from "./urlState";

export type UpdateView = (patch: Partial<ViewState>, push?: boolean) => void;

/** View state kept in the URL: `push` adds a history entry (selection), otherwise the entry is replaced (filters). */
export function useViewState(): [ViewState, UpdateView] {
  const [view, setView] = useState<ViewState>(() => parseView(window.location.search));
  const current = useRef(view);

  useEffect(() => {
    const onPop = () => {
      current.current = parseView(window.location.search);
      setView(current.current);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const update = useCallback<UpdateView>((patch, push = false) => {
    const next = { ...current.current, ...patch };
    current.current = next;
    writeView(next, push);
    setView(next);
  }, []);

  return [view, update];
}
