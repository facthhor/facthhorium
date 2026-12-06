// Keep old observation pixels in the Pi session and fit the outbound request to Loom.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const imageLimit = 16; // program/control.loom, chat_image_limits
// Base64 image bytes per request. The relay and Loom accept request bodies up to
// 32 MiB (server.py, REQUEST_BODY_BYTES); the rest is room for the text.
export const byteBudget = 24 * 1024 * 1024;
// One budget covers both limits: every image counts as at least this many bytes,
// so 16 small screenshots fill it exactly.
const imageFloor = byteBudget / imageLimit;
// Trim whole runs of half the budget (8 small screenshots) so the request prefix
// stays byte-identical between trims and Loom's prefix cache keeps hitting.
// Dropping one image per new screenshot would change early history on every
// turn and force a full re-prefill.
const run = byteBudget / 2;
// Model ids served through Facthhorium. rati0's loader also adds every llama-swap id whose launcher is
// serve-facthhorium.sh, so a renamed preset keeps its trim.
export const routes = new Set([
  "inkling-2-facthhorium", "inkling-preview", "inkling-2-mini-loom", "inkling-2-mini-256k-vision",
  "inkling-2-dflash2-xs", "inkling-2-dflash2-km",
]);
const observationTools = new Set([
  "look", "computer_capture", "computer_wait", "computer_input", "browser_capture", "browser_action",
]);

// How many of the oldest droppable images to drop. `sizes` are the droppable
// images' base64 lengths, oldest first; `fixed` those of the images that stay
// (user attachments, other tools, the current tool results). Each droppable
// image belongs to run floor(counted bytes before it / run). New images only
// extend the list, so the runs never move; whole runs go, oldest first, until
// the rest fits. The count stays the same until the total crosses another run.
export function dropCount(sizes: number[], fixed: number[]): number {
  const counted = (size: number) => Math.max(size, imageFloor);
  let total = 0;
  for (const size of [...sizes, ...fixed]) total += counted(size);
  let offset = 0;
  let count = 0;
  while (total > byteBudget && count < sizes.length) {
    const current = Math.floor(offset / run);
    while (count < sizes.length && Math.floor(offset / run) === current) {
      offset += counted(sizes[count]);
      total -= counted(sizes[count]);
      count++;
    }
  }
  return count;
}

export default function facthhoriumImages(pi: ExtensionAPI) {
  pi.on("context", (event, ctx) => {
    if (ctx.model?.provider !== "llamaswap" || !routes.has(ctx.model.id)) return;
    const messages = event.messages;
    let current = messages.length;
    while (current && messages[current - 1].role === "toolResult") current--;
    const droppable = (message: (typeof messages)[number], index: number) =>
      index < current && message.role === "toolResult" && observationTools.has(message.toolName);

    const sizes: number[] = [];
    const fixed: number[] = [];
    messages.forEach((message, index) => {
      if (!("content" in message) || !Array.isArray(message.content)) return;
      for (const block of message.content)
        if (block.type === "image") (droppable(message, index) ? sizes : fixed).push(block.data.length);
    });
    let excess = dropCount(sizes, fixed);
    if (!excess) return;
    const limited = messages.map((message, index) => {
      if (!excess || message.role !== "toolResult" || !droppable(message, index)) return message;
      let removed = 0;
      const content = message.content.filter(block => {
        if (block.type !== "image" || !excess) return true;
        excess--;
        removed++;
        return false;
      });
      if (!removed) return message;
      const what = removed === 1 ? "screenshot" : `${removed} screenshots`;
      content.push({ type: "text", text: `[Earlier ${message.toolName} ${what} omitted to fit the image limit.]` });
      return { ...message, content };
    });
    if (limited.some((message, index) => message !== messages[index])) return { messages: limited };
  });
}
