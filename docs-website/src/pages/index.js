// SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
//
// SPDX-License-Identifier: Apache-2.0

import React, {useEffect} from 'react';
import Head from '@docusaurus/Head';
import Link from '@docusaurus/Link';
import {useHistory} from '@docusaurus/router';

export default function Home() {
  const history = useHistory();

  useEffect(() => {
    // Redirect to the docs intro page immediately
    history.replace('/docs/intro');
  }, [history]);

  return (
    <main>
      <Head><link rel="alternate" type="text/markdown" href="/index.md" /></Head>
      <h1>Haystack documentation</h1>
      <p>Learn how to build agents and retrieval pipelines with Haystack.</p>
      <p><Link to="/docs/intro">Introduction to Haystack</Link></p>
      <p><Link to="/reference/">Browse the Haystack Python API reference</Link></p>
      <p><a href="/llms.txt">Documentation index for AI tools</a></p>
    </main>
  );
}
