(function () {
  'use strict';

  var root = document.documentElement;
  var body = document.body;
  var STORAGE_KEY = root.getAttribute('data-storage-key') || 'mineru-reader-theme';

  // ------------------------------------------------------------------
  // 1. Theme Toggle (Dark default, Light option, persisted)
  // ------------------------------------------------------------------
  var themeBtn = document.getElementById('theme-toggle');
  var themeIcon = document.getElementById('theme-icon');
  var themeLabel = document.getElementById('theme-label');

  var SUN_SVG =
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/>' +
    '<line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>' +
    '<line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/>' +
    '<line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/>' +
    '<line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>';

  var MOON_SVG =
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

  function applyTheme(theme) {
    root.setAttribute('data-theme', theme);
    if (themeIcon && themeLabel && themeBtn) {
      if (theme === 'dark') {
        themeIcon.innerHTML = SUN_SVG;
        themeLabel.textContent = 'Sáng';
        themeBtn.setAttribute('aria-label', 'Chuyển sang giao diện sáng');
      } else {
        themeIcon.innerHTML = MOON_SVG;
        themeLabel.textContent = 'Tối';
        themeBtn.setAttribute('aria-label', 'Chuyển sang giao diện tối');
      }
    }
  }

  applyTheme(root.getAttribute('data-theme') || 'dark');

  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      applyTheme(next);
      try { localStorage.setItem(STORAGE_KEY, next); } catch (_) {}
    });
  }

  // ------------------------------------------------------------------
  // 2. Sidebar Collapse (Desktop) & Drawer (Mobile <= 1024px)
  // ------------------------------------------------------------------
  var sidebarBtn = document.getElementById('sidebar-toggle');
  var backdrop = document.getElementById('sidebar-backdrop');
  var MOBILE_BP = 1024;

  function isMobile() {
    return window.innerWidth <= MOBILE_BP;
  }

  function closeMobileSidebar() {
    body.classList.remove('sidebar-open');
    if (sidebarBtn) sidebarBtn.setAttribute('aria-expanded', 'false');
  }

  if (sidebarBtn) {
    if (isMobile()) {
      sidebarBtn.setAttribute('aria-expanded', 'false');
    }
    sidebarBtn.addEventListener('click', function () {
      if (isMobile()) {
        var open = body.classList.toggle('sidebar-open');
        sidebarBtn.setAttribute('aria-expanded', String(open));
      } else {
        var collapsed = body.classList.toggle('sidebar-collapsed');
        sidebarBtn.setAttribute('aria-expanded', String(!collapsed));
      }
    });
  }

  if (backdrop) {
    backdrop.addEventListener('click', closeMobileSidebar);
  }

  // ------------------------------------------------------------------
  // 3. TOC Search Filter & Active-Section Highlight on Scroll (H1..H4)
  // ------------------------------------------------------------------
  var tocSearch = document.getElementById('toc-search');
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc-link'));

  function normalizeVi(str) {
    return (str || '')
      .replace(/\u0111/g, 'd')
      .replace(/\u0110/g, 'D')
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase();
  }

  if (tocSearch) {
    tocSearch.addEventListener('input', function () {
      var q = normalizeVi(tocSearch.value.trim());
      tocLinks.forEach(function (link) {
        var li = link.parentElement;
        if (!li) return;
        var match = !q || normalizeVi(link.textContent).indexOf(q) !== -1;
        li.style.display = match ? '' : 'none';
      });
    });
  }

  tocLinks.forEach(function (link) {
    link.addEventListener('click', function () {
      if (isMobile()) closeMobileSidebar();
    });
  });

  var headings = tocLinks
    .map(function (link) {
      var id = link.getAttribute('data-target');
      return id ? document.getElementById(id) : null;
    })
    .filter(Boolean);

  var linkById = {};
  tocLinks.forEach(function (link) {
    var target = link.getAttribute('data-target');
    if (target) linkById[target] = link;
  });

  var activeId = null;
  function setActiveToc(id) {
    if (!id || id === activeId) return;
    activeId = id;
    tocLinks.forEach(function (l) { l.classList.remove('active'); });
    var activeLink = linkById[id];
    if (activeLink) {
      activeLink.classList.add('active');
      var nav = document.querySelector('.sidebar-nav');
      if (nav) {
        var top = activeLink.offsetTop;
        var bottom = top + activeLink.offsetHeight;
        if (top < nav.scrollTop + 24 || bottom > nav.scrollTop + nav.clientHeight - 24) {
          nav.scrollTo({ top: Math.max(0, top - nav.clientHeight / 3), behavior: 'smooth' });
        }
      }
    }
  }

  var mainWrap = document.getElementById('main-content');
  var progressBar = document.getElementById('progress-bar');

  function updateOnScroll() {
    var scrollTop = mainWrap ? mainWrap.scrollTop : window.scrollY;
    var scrollMax = mainWrap
      ? (mainWrap.scrollHeight - mainWrap.clientHeight)
      : (document.documentElement.scrollHeight - window.innerHeight);
    if (progressBar) {
      var pct = scrollMax > 0 ? Math.min(100, Math.max(0, (scrollTop / scrollMax) * 100)) : 0;
      progressBar.style.width = pct.toFixed(1) + '%';
    }
    var baseTop = mainWrap ? mainWrap.getBoundingClientRect().top : 0;
    var offset = baseTop + 60;
    var current = headings.length ? headings[0].id : null;
    if (headings.length && scrollMax > 0 && scrollTop >= scrollMax - 2) {
      current = headings[headings.length - 1].id;
    } else {
      for (var i = 0; i < headings.length; i++) {
        if (headings[i].getBoundingClientRect().top <= offset) {
          current = headings[i].id;
        } else {
          break;
        }
      }
    }
    setActiveToc(current);
  }

  var scrollTick = false;
  function onScrollEvent() {
    if (!scrollTick) {
      window.requestAnimationFrame(function () {
        updateOnScroll();
        scrollTick = false;
      });
      scrollTick = true;
    }
  }
  if (mainWrap) mainWrap.addEventListener('scroll', onScrollEvent, { passive: true });
  window.addEventListener('scroll', onScrollEvent, { passive: true });

  updateOnScroll();

  // ------------------------------------------------------------------
  // 4. Click-to-Zoom Lightbox Modal (preserves MathML via innerHTML)
  // ------------------------------------------------------------------
  var lightbox = document.getElementById('lightbox');
  var lbImg = document.getElementById('lightbox-img');
  var lbCap = document.getElementById('lightbox-caption');
  var lbClose = document.getElementById('lightbox-close');
  var lastTrigger = null;

  function cloneWithoutIds(el) {
    var clone = el.cloneNode(true);
    if (clone.removeAttribute) clone.removeAttribute('id');
    if (clone.querySelectorAll) {
      clone.querySelectorAll('[id]').forEach(function (node) {
        node.removeAttribute('id');
      });
    }
    return clone.innerHTML;
  }

  function openLightbox(imgEl) {
    if (!lightbox || !lbImg) return;
    lastTrigger = imgEl;
    lbImg.src = imgEl.getAttribute('src') || '';
    lbImg.alt = imgEl.getAttribute('alt') || '';
    if (lbCap) {
      var fig = imgEl.closest('figure');
      var figcap = fig ? fig.querySelector('figcaption') : null;
      var panel = imgEl.closest('.fig-panel');
      var sub = panel ? panel.querySelector('.fig-sublabel') : null;
      if (figcap) {
        lbCap.innerHTML = cloneWithoutIds(figcap) + (sub ? ' \u2014 ' + cloneWithoutIds(sub) : '');
      } else if (sub) {
        lbCap.innerHTML = cloneWithoutIds(sub);
      } else {
        lbCap.textContent = imgEl.getAttribute('alt') || '';
      }
    }
    lightbox.classList.add('open');
    lightbox.setAttribute('aria-hidden', 'false');
    if (mainWrap) mainWrap.style.overflowY = 'hidden';
    if (lbClose) lbClose.focus();
  }

  function closeLightbox() {
    if (!lightbox || !lightbox.classList.contains('open')) return;
    lightbox.classList.remove('open');
    lightbox.setAttribute('aria-hidden', 'true');
    if (mainWrap) mainWrap.style.overflowY = '';
    if (lastTrigger && typeof lastTrigger.focus === 'function') {
      lastTrigger.focus();
    }
  }

  document.querySelectorAll('img[data-zoomable]').forEach(function (img) {
    img.setAttribute('tabindex', '0');
    img.setAttribute('role', 'button');
    img.setAttribute('title', 'Nhấp để phóng to hình');
    img.addEventListener('click', function () { openLightbox(img); });
    img.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openLightbox(img);
      }
    });
  });

  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  if (lightbox) {
    lightbox.addEventListener('click', function (e) {
      if (e.target === lightbox) closeLightbox();
    });
  }

  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') {
      closeLightbox();
      if (isMobile()) closeMobileSidebar();
    }
  });

  // ------------------------------------------------------------------
  // 5. Copy Code Buttons
  // ------------------------------------------------------------------
  document.querySelectorAll('[data-copy-code]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var block = btn.closest('.code-block');
      var codeEl = block ? block.querySelector('pre code') : null;
      if (!codeEl) return;
      var text = codeEl.textContent || '';
      var label = btn.querySelector('span');

      function markCopied() {
        btn.classList.add('copied');
        if (label) label.textContent = 'Đã chép';
        setTimeout(function () {
          btn.classList.remove('copied');
          if (label) label.textContent = 'Sao chép';
        }, 1800);
      }

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied).catch(function () {
          fallbackCopy(text, markCopied);
        });
      } else {
        fallbackCopy(text, markCopied);
      }
    });
  });

  function fallbackCopy(text, onDone) {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); onDone(); } catch (_) {}
    document.body.removeChild(ta);
  }

  // ------------------------------------------------------------------
  // 6. Print Helper: Auto-expand collapsible <details class="callout">
  // ------------------------------------------------------------------
  var printExpandedDetails = [];
  window.addEventListener('beforeprint', function () {
    printExpandedDetails = [];
    document.querySelectorAll('details.callout').forEach(function (det) {
      if (!det.open) {
        det.open = true;
        printExpandedDetails.push(det);
      }
    });
  });
  window.addEventListener('afterprint', function () {
    printExpandedDetails.forEach(function (det) {
      det.open = false;
    });
    printExpandedDetails = [];
  });
})();
