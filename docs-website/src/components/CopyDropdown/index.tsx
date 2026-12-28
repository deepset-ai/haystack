// SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
//
// SPDX-License-Identifier: Apache-2.0

import React, { useState, useRef, useEffect } from 'react';
import styles from './styles.module.css';

// Icon imports
import CopyIcon from '@site/static/img/copy.svg';
import ChevronDownIcon from '@site/static/img/chevron-down.svg';
import MarkdownIcon from '@site/static/img/markdown.svg';
import PDFIcon from '@site/static/img/pdf.svg';

const SparkleIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 2l2.09 6.26L20 10l-5.91 1.74L12 18l-2.09-6.26L4 10l5.91-1.74L12 2z" />
    <path d="M20 16l1 3 3 1-3 1-1 3-1-3-3-1 3-1 1-3z" />
  </svg>
);

const ExternalLinkIcon = () => (
  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
    <polyline points="15 3 21 3 21 9" />
    <line x1="10" y1="14" x2="21" y2="3" />
  </svg>
);

const AI_ASSISTANTS = [
  { name: 'ChatGPT', buildUrl: (prompt: string) => `https://chatgpt.com/?q=${encodeURIComponent(prompt)}` },
  { name: 'Claude', buildUrl: (prompt: string) => `https://claude.ai/new?q=${encodeURIComponent(prompt)}` },
  { name: 'Perplexity', buildUrl: (prompt: string) => `https://www.perplexity.ai/search?q=${encodeURIComponent(prompt)}` },
];

interface CopyDropdownProps {
  className?: string;
}

export default function CopyDropdown({ className }: CopyDropdownProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [copyLabel, setCopyLabel] = useState('Copy');
  const dropdownRef = useRef<HTMLDivElement>(null);

  const markdownUrl = isOpen
    ? document.querySelector<HTMLLinkElement>('link[rel="alternate"][type="text/markdown"]')?.href
    : undefined;

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleCopyPage = async () => {
    if (!markdownUrl) return;
    try {
      // Start the clipboard write during the click, before the network request completes.
      const text = fetch(markdownUrl).then(async response => {
        if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
          throw new Error('Markdown unavailable');
        }
        return new Blob([await response.text()], { type: 'text/plain' });
      });
      await navigator.clipboard.write([new ClipboardItem({ 'text/plain': text })]);
      setCopyLabel('Copied!');
    } catch (err) {
      console.error('Failed to copy:', err);
      setCopyLabel('Copy failed');
    }
    setTimeout(() => setCopyLabel('Copy'), 2000);
    setIsOpen(false);
  };

  const handleExportPDF = () => {
    window.print();
    setIsOpen(false);
  };

  const handleAskAI = (buildUrl: (prompt: string) => string) => {
    const prompt = `Read this page ${window.location.href} and answer my questions about it.`;
    window.open(buildUrl(prompt), '_blank', 'noopener,noreferrer');
    setIsOpen(false);
  };

  return (
    <div className={`${styles.copyDropdownContainer} ${className || ''}`} ref={dropdownRef}>
      <button
        className={`${styles.copyButton} ${copyLabel === 'Copied!' ? styles.success : ''}`}
        onClick={() => setIsOpen(!isOpen)}
        aria-expanded={isOpen}
        aria-haspopup="true"
      >
        <CopyIcon />
        <span>{copyLabel}</span>
        <ChevronDownIcon />
      </button>

      {isOpen && (
        <div className={styles.dropdownMenu}>
          <button className={styles.menuItem} onClick={handleCopyPage} disabled={!markdownUrl}>
            <CopyIcon />
            <div className={styles.menuItemContent}>
              <span className={styles.menuItemTitle}>Copy page</span>
              <span className={styles.menuItemDescription}>Copy page as Markdown for LLMs</span>
            </div>
          </button>

          <a className={styles.menuItem} href={markdownUrl} target="_blank" rel="noopener noreferrer" onClick={() => setIsOpen(false)}>
            <MarkdownIcon />
            <div className={styles.menuItemContent}>
              <span className={styles.menuItemTitle}>View as Markdown</span>
              <span className={styles.menuItemDescription}>View this page as plain text</span>
            </div>
          </a>

          <div className={styles.menuDivider} />

          <button className={styles.menuItem} onClick={handleExportPDF}>
            <PDFIcon />
            <div className={styles.menuItemContent}>
              <span className={styles.menuItemTitle}>Export as PDF</span>
              <span className={styles.menuItemDescription}>Save this page as a PDF file</span>
            </div>
          </button>

          <div className={styles.menuDivider} />

          <div className={styles.menuSectionHeader}>
            <SparkleIcon />
            <span>Ask AI about this page</span>
          </div>

          {AI_ASSISTANTS.map(({ name, buildUrl }) => (
            <button key={name} className={styles.menuItem} onClick={() => handleAskAI(buildUrl)}>
              <SparkleIcon />
              <div className={styles.menuItemContent}>
                <span className={styles.menuItemTitle}>
                  {name}
                  <ExternalLinkIcon />
                </span>
                <span className={styles.menuItemDescription}>Open this page in {name}</span>
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
