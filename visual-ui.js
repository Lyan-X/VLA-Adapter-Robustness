(() => {
  'use strict';
  const hero = document.getElementById('hero-video');
  if (hero && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    hero.muted = true;
    hero.play().catch(() => {});
  }
  const dialog = document.getElementById('visual-dialog');
  const image = document.getElementById('visual-dialog-image');
  const caption = document.getElementById('visual-dialog-caption');
  if (!dialog || !image || !caption) return;
  let opener = null;
  document.querySelectorAll('.visual-zoom').forEach(button => {
    button.addEventListener('click', () => {
      opener = button;
      const source = button.querySelector('img');
      image.src = source.src;
      image.alt = source.alt;
      const label = button.querySelector('span');
      caption.textContent = label.textContent;
      dialog.showModal();
    });
  });
  document.getElementById('visual-dialog-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => { if (opener) opener.focus(); });
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
})();
