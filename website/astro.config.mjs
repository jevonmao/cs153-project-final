// @ts-check
import { defineConfig } from 'astro/config';
import tailwind from '@astrojs/tailwind';
import mdx from '@astrojs/mdx';

// https://astro.build/config
export default defineConfig({
  site: 'https://jevonmao.github.io',
  base: '/cs153-project',
  output: 'static',
  integrations: [tailwind(), mdx()],
});
