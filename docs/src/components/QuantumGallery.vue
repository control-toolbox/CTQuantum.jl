<script setup lang="ts">
// The example gallery as cards, in reading order: an illustration of the problem, the title,
// the story, what the example introduces, and its facts. Data in quantum-examples.ts. The
// illustrations are drawn by docs/illustrations.jl at build time; when one is missing, the
// card shows no image.
import { reactive } from 'vue'
import { withBase } from 'vitepress'
import { examples } from './quantum-examples'

// the folder of the pages in the site, empty at the root
const props = withDefaults(defineProps<{ base?: string }>(), { base: '' })
const missing = reactive<Record<string, boolean>>({})
</script>

<template>
  <div class="oc-gallery">
    <a
      v-for="(ex, i) in examples"
      :key="ex.id"
      class="oc-card"
      :href="withBase(`${props.base}/examples/${ex.id}`)"
    >
      <div v-if="!missing[ex.id]" class="oc-card-thumb">
        <img
          :src="withBase(`${props.base}/gallery/${ex.id}.svg`)"
          :alt="`Illustration of the problem: ${ex.title}`"
          loading="lazy"
          @error="missing[ex.id] = true"
        />
      </div>
      <div class="oc-card-body">
        <div class="oc-card-title">{{ i + 1 }}. {{ ex.title }}</div>
        <p class="oc-card-story">{{ ex.story }}</p>
        <p class="oc-card-introduces"><strong>Introduces:</strong> {{ ex.introduces }}</p>
        <div class="oc-facts">
          <span v-for="fact in ex.facts" :key="fact" class="oc-fact">{{ fact }}</span>
        </div>
      </div>
    </a>
  </div>
</template>
