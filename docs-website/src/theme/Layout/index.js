// SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
//
// SPDX-License-Identifier: Apache-2.0

import React from 'react';
import Head from '@docusaurus/Head';
import {useLocation} from '@docusaurus/router';
import useRouteContext from '@docusaurus/useRouteContext';
import Layout from '@theme-original/Layout';

export default function LayoutWrapper(props) {
  const {plugin} = useRouteContext();
  const {pathname} = useLocation();
  // Docusaurus assigns its catch-all NotFound route to the native plugin.
  if (plugin.name === 'native') return <Layout {...props} />;
  return (
    <>
      <Head>
        <link rel="alternate" type="text/markdown" href={pathname.replace(/\/$/, '') + '.md'} />
      </Head>
      <p className="sr-only">Documentation index: <a href="/llms.txt">llms.txt</a></p>
      <Layout {...props} />
    </>
  );
}
