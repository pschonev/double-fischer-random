import type { TreeNodeDTO } from "../api";

export interface IndexedNode {
  node: TreeNodeDTO;
  parent: TreeNodeDTO | null;
}

export type TreeIndex = ReadonlyMap<number, IndexedNode>;

export function indexTree(root: TreeNodeDTO): TreeIndex {
  const index = new Map<number, IndexedNode>();
  const stack: IndexedNode[] = [{ node: root, parent: null }];
  for (let item = stack.pop(); item !== undefined; item = stack.pop()) {
    index.set(item.node.id, item);
    for (const child of item.node.children) stack.push({ node: child, parent: item.node });
  }
  return index;
}

export function pathTo(index: TreeIndex, id: number): TreeNodeDTO[] {
  const path: TreeNodeDTO[] = [];
  let current = index.get(id);
  while (current !== undefined) {
    path.push(current.node);
    current = current.parent === null ? undefined : index.get(current.parent.id);
  }
  return path.reverse();
}

export function sanSequence(path: TreeNodeDTO[]): string | null {
  const parts: string[] = [];
  for (const node of path.slice(1)) {
    if (node.san === null) return null;
    parts.push(node.depth % 2 === 1 ? `${(node.depth + 1) / 2}. ${node.san}` : node.san);
  }
  return parts.join(" ");
}
