document.addEventListener('DOMContentLoaded', function () {
  var burgers = document.querySelectorAll('.navbar-burger');
  burgers.forEach(function (burger) {
    burger.addEventListener('click', function () {
      var target = document.getElementById(burger.dataset.target);
      var expanded = burger.getAttribute('aria-expanded') !== 'true';
      burger.classList.toggle('is-active', expanded);
      burger.setAttribute('aria-expanded', String(expanded));
      burger.setAttribute('aria-label', expanded ? 'Close menu' : 'Open menu');
      if (target) target.classList.toggle('is-active', expanded);
    });
  });
  function closeMenu() {
    document.querySelectorAll('.navbar-burger, .navbar-menu').forEach(function (element) { element.classList.remove('is-active'); });
    burgers.forEach(function (burger) { burger.setAttribute('aria-expanded', 'false'); burger.setAttribute('aria-label', 'Open menu'); });
  }
  document.querySelectorAll('.navbar-menu a').forEach(function (link) { link.addEventListener('click', closeMenu); });
  document.addEventListener('keydown', function (event) { if (event.key === 'Escape') closeMenu(); });

  function blocks(container, count) {
    container.replaceChildren();
    for (var i = 0; i < count; i++) container.appendChild(document.createElement('span'));
  }
  document.querySelectorAll('.expert-row').forEach(function (row) { blocks(row.querySelector('.patch-track'), 60 / Number(row.dataset.scale)); });
  function setScales(scales) {
    document.querySelectorAll('.expert-row').forEach(function (row) {
      var active = scales.includes(Number(row.dataset.scale));
      row.classList.toggle('selected', active);
      row.querySelector('.expert-status').textContent = active ? 'Selected' : 'Inactive';
    });
    var finest = Math.min.apply(null, scales);
    var count = 60 / finest;
    blocks(document.getElementById('output-tokens'), count);
    document.getElementById('token-count').textContent = count;
    document.getElementById('output-caption').textContent = finest + '-minute native grid';
  }
  document.querySelectorAll('.demo-option').forEach(function (button) {
    button.addEventListener('click', function () {
      document.querySelectorAll('.demo-option').forEach(function (option) {
        var active = option === button;
        option.classList.toggle('is-active', active);
        option.setAttribute('aria-pressed', String(active));
      });
      setScales(button.dataset.scales.split(',').map(Number));
    });
  });
  setScales([5, 15]);

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return; } catch (error) { /* Use the local fallback below. */ }
    }
    var textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.cssText = 'position:fixed;left:-9999px';
    document.body.appendChild(textarea);
    textarea.select();
    try { if (!document.execCommand('copy')) throw new Error('Copy unavailable'); } finally { textarea.remove(); }
  }
  document.querySelectorAll('[data-copy-target]').forEach(function (button) {
    button.addEventListener('click', async function () {
      var target = document.getElementById(button.dataset.copyTarget);
      var label = button.querySelector('span:last-child');
      var status = document.querySelector('.copy-status');
      if (!target) return;
      try {
        await copyText(target.textContent);
        button.classList.add('is-success');
        label.textContent = 'Copied';
        status.textContent = 'Citation copied to clipboard.';
      } catch (error) {
        label.textContent = 'Copy failed';
        status.textContent = 'Select the citation text to copy it manually.';
      }
      window.setTimeout(function () { button.classList.remove('is-success'); label.textContent = 'Copy'; }, 2000);
    });
  });
  var scrollTopButton = document.getElementById('scroll-top-button');
  if (scrollTopButton) {
    function updateScrollButton() { scrollTopButton.classList.toggle('is-visible', window.scrollY > 400); }
    window.addEventListener('scroll', updateScrollButton, { passive: true });
    updateScrollButton();
    scrollTopButton.addEventListener('click', function () { window.scrollTo({ top: 0, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' }); });
  }
});
