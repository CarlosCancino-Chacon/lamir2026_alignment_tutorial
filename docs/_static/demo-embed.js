// Resize embedded demo iframes to the height reported by the demo page.
window.addEventListener("message", (event) => {
  if (!event.data || event.data.type !== "demo-height") return;
  document.querySelectorAll("iframe.demo-frame").forEach((frame) => {
    if (frame.contentWindow === event.source) {
      frame.style.height = event.data.height + "px";
    }
  });
});
