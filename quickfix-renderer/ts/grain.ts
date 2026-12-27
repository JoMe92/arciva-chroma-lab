/** The kind of film, for groups in a menu. */
export type GrainGroup = 'blackWhite' | 'negative' | 'slide' | 'cine';

export interface GrainProfile {
    /** The value for `grain.profile`. */
    id: string;
    group: GrainGroup;
    /** The share of independent colors if `grain.color` is left out. */
    color: number;
    /** Whether `grain.format` makes sense. Super 8 and Super 16 are formats themselves. */
    formats: boolean;
}

/** All films of the renderer, in the order of a menu. Needs no WASM. */
export const GRAIN_PROFILES: readonly GrainProfile[] = [
    { id: 'bw-fine-50', group: 'blackWhite', color: 0, formats: true },
    { id: 'bw-classic-400', group: 'blackWhite', color: 0, formats: true },
    { id: 'bw-modern-100', group: 'blackWhite', color: 0, formats: true },
    { id: 'bw-modern-400', group: 'blackWhite', color: 0, formats: true },
    { id: 'bw-pushed-1600', group: 'blackWhite', color: 0, formats: true },
    { id: 'bw-pushed-3200', group: 'blackWhite', color: 0, formats: true },
    { id: 'neg-portrait-160', group: 'negative', color: 0.35, formats: true },
    { id: 'neg-portrait-400', group: 'negative', color: 0.35, formats: true },
    { id: 'neg-everyday-200', group: 'negative', color: 0.35, formats: true },
    { id: 'neg-lowlight-800', group: 'negative', color: 0.4, formats: true },
    { id: 'slide-50', group: 'slide', color: 0.25, formats: true },
    { id: 'slide-100', group: 'slide', color: 0.25, formats: true },
    { id: 'cine-50d', group: 'cine', color: 0.3, formats: true },
    { id: 'cine-250d', group: 'cine', color: 0.3, formats: true },
    { id: 'cine-500t', group: 'cine', color: 0.35, formats: true },
    { id: 'cine-super16', group: 'cine', color: 0.3, formats: false },
    { id: 'cine-super8', group: 'cine', color: 0.3, formats: false },
];
