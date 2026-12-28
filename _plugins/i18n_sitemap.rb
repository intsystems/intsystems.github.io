# frozen_string_literal: true

Jekyll::Hooks.register :site, :post_read do |site|
  next if site.config['lang'] == site.config['default_lang']

  # These pages stay available with localized navigation and an English canonical URL.
  site.collections.fetch('blogs').docs.each { |post| post.data['sitemap'] = false }
  site.pages.each { |page| page.data['sitemap'] = false if page.data['untranslated'] }

  # The language plugin removes shared assets after the sitemap generator collects them.
  shared = site.config.fetch('exclude_from_localizations')
  site.static_files.each do |file|
    root = file.relative_path.delete_prefix('/').split('/', 2).first
    file.data['sitemap'] = false if shared.include?(root)
  end
end
