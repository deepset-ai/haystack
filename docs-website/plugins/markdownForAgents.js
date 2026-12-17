// SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
//
// SPDX-License-Identifier: Apache-2.0

const fs = require('node:fs');
const path = require('node:path');
const cheerio = require('cheerio');
const TurndownService = require('turndown');

function markdownPath(route) {
  return (route.replace(/\/$/, '') || '/index') + '.md';
}

function renderTable(table, turndown) {
  const rows = Array.from(table.rows, row => Array.from(row.cells, cell =>
    turndown.turndown(cell).replace(/\|/g, '\\|').replace(/ *\n+/g, '<br>')
  ));
  if (!rows.length) return '';
  const width = Math.max(...rows.map(row => row.length));
  // Markdown requires a header even when the source table contains only data rows.
  if (!table.rows[0].querySelector('th')) rows.unshift([]);
  rows.splice(1, 0, Array(width).fill('---'));
  return rows.map(row => '| ' + Array.from({length: width}, (_, i) => row[i] || '').join(' | ') + ' |').join('\n');
}

function renderPage(html, pageUrl, routes, turndown) {
  const $ = cheerio.load(html);
  const version = $('.theme-doc-version-badge').first().text();
  const title = $('h1').first().text() || $('title').text().split(' | ')[0];
  const article = $('.theme-doc-markdown').first();
  const content = article.length ? article : $('main').first();
  content.find('nav, button, svg, script, style, .hash-link, .code-block-language-badge, .theme-doc-footer').remove();

  // Prism renders one div per line. Give Turndown plain code so it can choose a safe fence.
  content.find('pre > code').each((_, code) => {
    const lines = $(code).find('.token-line');
    if (lines.length) {
      $(code).text(lines.toArray().map(line => $(line).text().replace(/\n$/, '')).join('\n'));
    }
    const language = $(code).closest('[class*="language-"]').attr('class')?.match(/\blanguage-([\w+-]+)/)?.[0];
    if (language) $(code).addClass(language);
  });

  // Markdown has no tab switcher. Label each panel, keeping nested tab groups independent.
  content.find('.tabs-container').each((_, container) => {
    const tablist = $(container).children('[role="tablist"]');
    const labels = tablist.find('[role="tab"]');
    $(container).children().children('[role="tabpanel"]').each((i, panel) => {
      $(panel).before($('<p>').append($('<strong>').text(labels.eq(i).text())));
    });
    tablist.remove();
  });

  // Only published page routes have Markdown copies. Assets and redirect aliases keep their URLs.
  content.find('a[href], img[src]').each((_, el) => {
    const attr = el.name === 'a' ? 'href' : 'src';
    const href = $(el).attr(attr);
    if (href.startsWith('#')) return;
    const url = new URL(href, pageUrl);
    const route = url.pathname.replace(/\/$/, '') || '/';
    if (el.name === 'a' && url.origin === pageUrl.origin && routes.has(route)) {
      url.pathname = markdownPath(route);
    }
    $(el).attr(attr, url.href);
  });

  content.find('.theme-admonition').each((_, el) => {
    $(el).replaceWith($('<blockquote>').append($(el).contents()));
  });
  // Keep cell breaks inline so Turndown preserves the spaces around them.
  content.find('table br').replaceWith('&lt;br&gt;');
  const body = turndown.turndown(content.html() || '');
  return { title, version, body: content.find('h1').length ? body : `# ${title}\n\n${body}`.trimEnd() };
}

module.exports = function markdownForAgents(_context, { versionSegments }) {
  return {
    name: 'markdown-for-agents',
    postBuild({ outDir, routesPaths, routesBuildMetadata, siteConfig }) {
      const turndown = new TurndownService({ headingStyle: 'atx', codeBlockStyle: 'fenced', bulletListMarker: '-' });
      turndown.addRule('table', {
        filter: 'table',
        replacement: (_, node) => '\n\n' + renderTable(node, turndown) + '\n\n',
      });
      const pages = routesPaths.filter(route => !route.endsWith('/404.html'));
      const routes = new Set(pages.map(route => route.replace(/\/$/, '') || '/'));
      const reference = 'reference-index.txt';
      const referenceLinks = [];
      const versionLinks = {};
      const sections = {
        Overview: [],
        Documentation: [],
        'API reference': [`- [API reference index](${siteConfig.url}/${reference})`],
      };

      for (const route of pages) {
        const stem = path.join(outDir, route);
        const file = fs.existsSync(path.join(stem, 'index.html')) ? path.join(stem, 'index.html') : stem + '.html';
        const url = new URL(route, siteConfig.url);
        const { title, version, body } = renderPage(fs.readFileSync(file, 'utf8'), url, routes, turndown);
        const target = markdownPath(route);
        const header = [`> Documentation index: ${siteConfig.url}/llms.txt`, `Source: ${url.href}`, version].filter(Boolean);
        fs.writeFileSync(path.join(outDir, target), [...header, body].join('\n\n') + '\n');
        if (routesBuildMetadata[route]?.noIndex) continue;
        const label = title.replace(/[[\]]/g, '\\$&');
        const link = `- [${label}](${siteConfig.url}${target})`;
        const [, area, segment] = route.split('/');
        if ((area === 'docs' || area === 'reference') && versionSegments.includes(segment)) {
          // Vercel redirects numbered unstable snapshots to stable; Next has its own public routes.
          if (segment.endsWith('-unstable')) continue;
          (versionLinks[segment] ??= []).push(link);
        } else if (area === 'reference') referenceLinks.push(link);
        else if (area === 'docs') sections.Documentation.push(link);
        else if (route === '/' || route === '/versions') sections.Overview.push(link);
      }

      // Keep the main discovery index small while retaining every stable API page in a linked index.
      fs.writeFileSync(path.join(outDir, reference), '# Haystack API reference\n\n' + referenceLinks.sort().join('\n') + '\n');
      for (const [segment, links] of Object.entries(versionLinks)) {
        const name = segment === 'next' ? 'Next (unreleased)' : segment;
        const file = `version-${segment}.txt`;
        fs.writeFileSync(path.join(outDir, file), `# Haystack ${name}\n\n${links.sort().join('\n')}\n`);
        (sections['Other versions'] ??= []).push(`- [${name}](${siteConfig.url}/${file})`);
      }
      const index = [`# ${siteConfig.title}`, '> Haystack documentation and API reference for the latest stable release.'];
      for (const [section, links] of Object.entries(sections)) {
        index.push(`## ${section}`, links.sort().join('\n'));
      }
      fs.writeFileSync(path.join(outDir, 'llms.txt'), index.join('\n\n') + '\n');
    },
  };
};
