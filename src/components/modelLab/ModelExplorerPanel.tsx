import { Search } from 'lucide-react';
import { usePreferences } from '../../contexts/PreferencesContext';
import { getModelLabCopy } from '../../i18n/modelLabTranslations';
import type { ModelLabOverview, ModelSummary, PaginatedResponse } from '../../types/modelLab';
import {
  computeTotalPages,
  formatBytes,
  formatNum,
  formatPct,
} from '../../utils/modelLabFormat';
import { EmptyState, PanelSurface } from './ModelLabShared';

interface ModelExplorerPanelProps {
  overview: ModelLabOverview;
  modelsPage: PaginatedResponse<ModelSummary>;
  selectedModelId: string | null;
  familyFilter: string;
  versionFilter: string;
  seedFilter: string;
  searchQuery: string;
  includeReference: boolean;
  page: number;
  loading: boolean;
  onFamilyChange: (v: string) => void;
  onVersionChange: (v: string) => void;
  onSeedChange: (v: string) => void;
  onSearchChange: (v: string) => void;
  onIncludeReferenceChange: (v: boolean) => void;
  onClearFilters: () => void;
  onPageChange: (next: number) => void;
  onSelectModel: (modelId: string, openArchitecture?: boolean) => void;
}

export function ModelExplorerPanel({
  overview,
  modelsPage,
  selectedModelId,
  familyFilter,
  versionFilter,
  seedFilter,
  searchQuery,
  includeReference,
  page,
  loading,
  onFamilyChange,
  onVersionChange,
  onSeedChange,
  onSearchChange,
  onIncludeReferenceChange,
  onClearFilters,
  onPageChange,
  onSelectModel,
}: ModelExplorerPanelProps) {
  const { locale } = usePreferences();
  const copy = getModelLabCopy(locale);
  const totalPages = computeTotalPages(modelsPage.total, modelsPage.page_size);

  const hasActiveFilters = Boolean(familyFilter || versionFilter || seedFilter || searchQuery);

  return (
    <PanelSurface>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-display text-lg font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
            {copy.explorer.heading}
          </h3>
          <p className="mt-0.5 text-xs text-[#695F53] dark:text-[#8FA59A]">
            {copy.readOnlyNote}
          </p>
        </div>

        {hasActiveFilters && (
          <button
            type="button"
            onClick={onClearFilters}
            className="min-h-[40px] rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3.5 py-2 text-xs font-semibold text-[#1A1714] transition-colors hover:bg-[#E8E1D3] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:hover:bg-[#162B22] whitespace-nowrap shrink-0"
          >
            {copy.explorer.clearFilters}
          </button>
        )}
      </div>

      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">
            {copy.explorer.familyFilter}
          </span>
          <select
            value={familyFilter}
            onChange={(e) => onFamilyChange(e.target.value)}
            className="min-h-[40px] w-full rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2 text-xs font-medium text-[#1A1714] focus-visible:outline-2 focus-visible:outline-[#0B3D2E] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:focus-visible:outline-[#D4AF37]"
          >
            <option value="">{copy.explorer.allFamilies}</option>
            {overview.families.map((fam) => (
              <option key={fam.id} value={fam.id}>
                {fam.label}
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="mb-1 block text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">
            {copy.explorer.versionFilter}
          </span>
          <select
            value={versionFilter}
            onChange={(e) => onVersionChange(e.target.value)}
            className="min-h-[40px] w-full rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2 text-xs font-medium text-[#1A1714] focus-visible:outline-2 focus-visible:outline-[#0B3D2E] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:focus-visible:outline-[#D4AF37]"
          >
            <option value="">{copy.explorer.allVersions}</option>
            {overview.versions.map((ver) => (
              <option key={ver.id} value={ver.id}>
                {ver.label}
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="mb-1 block text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">
            {copy.explorer.seedFilter}
          </span>
          <select
            value={seedFilter}
            onChange={(e) => onSeedChange(e.target.value)}
            className="min-h-[40px] w-full rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-2 text-xs font-medium text-[#1A1714] focus-visible:outline-2 focus-visible:outline-[#0B3D2E] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:focus-visible:outline-[#D4AF37]"
          >
            <option value="">{copy.explorer.allSeeds}</option>
            {overview.seeds.map((s) => (
              <option key={s} value={String(s)}>
                {s}
              </option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="mb-1 block text-xs font-medium text-[#5F564B] dark:text-[#9CB0A6]">
            {locale === 'zh-TW' ? '搜尋' : 'Search'}
          </span>
          <div className="relative">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[#695F53] dark:text-[#8FA59A]"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder={copy.explorer.searchPlaceholder}
              className="min-h-[40px] w-full rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] py-2 pr-3 pl-8 text-xs text-[#1A1714] placeholder:text-[#8A8073] focus-visible:outline-2 focus-visible:outline-[#0B3D2E] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:placeholder:text-[#667B71] dark:focus-visible:outline-[#D4AF37]"
            />
          </div>
        </label>
      </div>

      <label className="mt-3 inline-flex min-h-[36px] cursor-pointer items-center gap-2 text-xs text-[#5F564B] dark:text-[#9CB0A6]">
        <input
          type="checkbox"
          checked={includeReference}
          onChange={(e) => onIncludeReferenceChange(e.target.checked)}
          className="h-4 w-4 rounded border-[#DDD5C4] accent-[#0B3D2E] dark:accent-[#D4AF37]"
        />
        <span>{copy.explorer.includeReference}</span>
      </label>

      <div className="mt-4">
        {loading ? (
          <div className="space-y-2 py-4">
            {Array.from({ length: 5 }).map((_, i) => (
              <div key={i} className="h-10 rounded bg-[#E8E1D3]/70 dark:bg-[#162B22]/70" />
            ))}
          </div>
        ) : modelsPage.items.length === 0 ? (
          <EmptyState message={copy.empty} />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[780px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#DDD5C4] text-[#5F564B] dark:border-[#1E352B] dark:text-[#9CB0A6]">
                  <th className="py-2.5 pr-4 font-semibold">{copy.explorer.colModel}</th>
                  <th className="py-2.5 pr-4 font-semibold">{copy.explorer.colFamily}</th>
                  <th className="py-2.5 pr-4 text-right font-semibold">{copy.explorer.colSeed}</th>
                  <th className="py-2.5 pr-4 font-semibold">{copy.explorer.colDataset}</th>
                  <th className="py-2.5 pr-4 text-right font-semibold">{copy.explorer.colRegret}</th>
                  <th className="py-2.5 pr-4 text-right font-semibold">{copy.explorer.colAgree}</th>
                  <th className="py-2.5 pr-4 text-right font-semibold">{copy.explorer.colSize}</th>
                  <th className="py-2.5 text-right font-semibold">{copy.explorer.colAction}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8E1D3] dark:divide-[#1E352B]/70">
                {modelsPage.items.map((m) => {
                  const isSelected = m.model_id === selectedModelId;
                  return (
                    <tr
                      key={m.model_id}
                      onClick={() => onSelectModel(m.model_id)}
                      className={`cursor-pointer transition-colors ${
                        isSelected
                          ? 'bg-[#0B3D2E]/8 dark:bg-[#135A44]/25'
                          : 'hover:bg-[#F3EFE6]/80 dark:hover:bg-[#101F19]/80'
                      }`}
                    >
                      <td className="py-3 pr-4">
                        <div className="font-semibold text-[#1A1714] dark:text-[#FBF9F4]">
                          {m.display_name}
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] text-[#695F53] dark:text-[#8FA59A]">
                          {m.model_version}
                          {m.is_reference_model ? ` · ${copy.explorer.referenceOnly}` : ''}
                        </div>
                      </td>
                      <td className="py-3 pr-4 text-[#3A332B] dark:text-[#C7D3CC]">
                        {m.family_label}
                      </td>
                      <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#3A332B] dark:text-[#C7D3CC]">
                        {m.seed !== null ? m.seed : copy.notProvided}
                      </td>
                      <td className="py-3 pr-4 font-mono text-[11px] text-[#3A332B] dark:text-[#C7D3CC]">
                        {m.dataset_id ?? copy.notProvided}
                      </td>
                      <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#1A1714] dark:text-[#FBF9F4]">
                        {formatNum(m.eval_preview?.mean_regret, 4, copy.notProvided)}
                      </td>
                      <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#1A1714] dark:text-[#FBF9F4]">
                        {formatPct(m.eval_preview?.oracle_agreement_rate, 1, copy.notProvided)}
                      </td>
                      <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#3A332B] dark:text-[#C7D3CC]">
                        {m.has_checkpoint ? formatBytes(m.checkpoint_size_bytes) : '—'}
                      </td>
                      <td className="py-3 text-right">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectModel(m.model_id, true);
                          }}
                          className={`min-h-[34px] rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                            isSelected
                              ? 'bg-[#0B3D2E] text-[#FBF9F4] dark:bg-[#135A44] dark:text-[#EAD07A]'
                              : 'border border-[#DDD5C4] bg-[#FBF9F4] text-[#1A1714] hover:bg-[#E8E1D3] dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6] dark:hover:bg-[#162B22]'
                          }`}
                        >
                          {isSelected ? copy.explorer.selected : copy.explorer.inspect}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {modelsPage.total > modelsPage.page_size && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#E8E1D3] pt-3.5 text-xs text-[#5F564B] dark:border-[#1E352B] dark:text-[#9CB0A6]">
          <span className="tabular-nums">
            {copy.explorer.pageInfo(page, totalPages, modelsPage.total)}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => onPageChange(page - 1)}
              className="min-h-[36px] rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-1.5 text-xs font-semibold text-[#1A1714] disabled:cursor-not-allowed disabled:opacity-45 dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6]"
            >
              {copy.explorer.prev}
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => onPageChange(page + 1)}
              className="min-h-[36px] rounded-lg border border-[#DDD5C4] bg-[#F3EFE6] px-3 py-1.5 text-xs font-semibold text-[#1A1714] disabled:cursor-not-allowed disabled:opacity-45 dark:border-[#1E352B] dark:bg-[#101F19] dark:text-[#F3EFE6]"
            >
              {copy.explorer.next}
            </button>
          </div>
        </div>
      )}
    </PanelSurface>
  );
}
