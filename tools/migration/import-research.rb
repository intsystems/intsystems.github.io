# Read the published table cells so Kramdown resolves punctuation and nested URLs.
require "cgi"
require "fileutils"
require "yaml"

abort "Import requires an empty research directory" if File.exist?("content/research")

def plain(html)
  CGI.unescapeHTML(html).gsub(/\A[[:space:]]+|[[:space:]]+\z/, "")
end

def items(cell)
  result = []
  tail = cell
  while (link = tail.match(/<a href="([^"]*)">([^<]*)<\/a>/))
    url, label = link.captures.map { |value| plain(value) }
    # The original contains a Markdown link nested inside Strijov's href.
    url = url[/\]\((http.*)\)$/, 1] if url.start_with?("[http")
    abort "Invalid link in #{cell}" unless url&.match?(%r{^https?://})
    before = CGI.unescapeHTML(link.pre_match.gsub("<br />", "\n"))
    item = {"label"=>label, "url"=>url}
    item["before"] = before unless before == (result.empty? ? "" : ", ")
    result << item
    tail = link.post_match
  end
  unless plain(tail).empty?
    item = {"label"=>plain(tail)}
    item["before"] = tail[/^\s*/] unless result.empty?
    result << item
  end
  result
end

# Fall 2026 transliterations and family-name-first submissions.
# Retain the published spelling and supervisor even when the roster differs.
fall_2026 = {
  "Aleksandr Zabarianskii"=>"zabaryanskiy_a", "Altay Eynullayev"=>"eynullaev_ae",
  "Daniil Ignatiev"=>"ignatev_d", "Dmitrii Vasilenko"=>"vasilenko_da",
  "Fedor Sobolevsky"=>"sobolevskiy_fa", "German Gritsai"=>"gritsay_gm",
  "Kseniia Ibragimova"=>"ibragimova_k", "Meshkov Vladislav"=>"meshkov_vs",
  "Muhammadsharif Nabiev"=>"nabiev_mf", "Papai Ivan"=>"papay_id",
  "Sergei Dementev"=>"dementev_sa", "Vladimir Chaikin"=>"chaykin_v",
}

names = Hash.new { |hash, name| hash[name] = [] }
Dir["content/people/*.md"].each do |path|
  next if File.basename(path, ".md").include?(".")
  p = YAML.load_file(path)
  next unless p["education"]
  p["name"].values.each { |name| names[name] << File.basename(path, ".md") }
end

{"nir"=>"reports", "thesis"=>"theses"}.each do |page,kind|
  source = File.read("_site/materials/#{page}/index.html")
  folder = "content/research/#{kind}"
  FileUtils.mkdir_p(folder)
  intro = File.read("_i18n/en/#{page}.md").split(/^### /).first.rstrip.gsub("{{ site.baseurl }}/materials/", "../")
  File.write("#{folder}/en.md", intro + "\n")
  count = 0
  source.scan(/<h3 id="([^"]+)">[^<]+<\/h3>(.*?)(?=<h3 |<\/main>)/m).each do |term,section|
    dir = "#{folder}/#{term.tr('-', '_')}"
    FileUtils.mkdir_p(dir)
    order = 0
    section.scan(/<h4 id="[^"]+">([^<]+)<\/h4>\s*<table>.*?<tbody>(.*?)<\/tbody>/m).each do |heading,body|
      level = {"Bachelor"=>"bachelor","Master"=>"master","PhD"=>"phd"}.fetch(heading[/^\w+/])
      body.scan(/<tr>(.*?)<\/tr>/m).each do |row,|
        cells = row.scan(/<td[^>]*>(.*?)<\/td>/m).flatten
        next if cells.all? { |cell| plain(cell).empty? }
        author = items(cells.shift.gsub(/<a href="">([^<]*)<\/a>/,'\\1')).fetch(0)
        name = author.fetch("label")
        id = names[name].one? ? names[name].first : nil
        id ||= fall_2026[name] if term == "fall-2026"
        slug = id || name.downcase.gsub(/[^[:alnum:]]+/, "-").delete_suffix("-")
        path = "#{dir}/#{slug}.yml"
        abort "Ambiguous record #{path}" if File.exist?(path)
        year = heading[/\((\d)/,1]
        year = plain(cells.shift) if page == "nir" && level == "phd"
        data = {"student"=>id, "student_name"=>(name unless id && names[name].include?(id)), "student_url"=>author["url"],
                "level"=>level, "year"=>(Integer(year) if year && !year.empty?),
                "title"=>plain(cells.shift), "supervisors"=>items(cells.shift)}
        if page == "nir"
          data["links"] = cells.flat_map { |cell| items(cell) }
        else
          abort "Unexpected thesis columns" unless cells.size == 3
          %w[project paper slides].zip(cells).each do |key,cell|
            links = items(cell)
            abort "Unexpected #{key}" unless links.one?
            data[key] = links.first
          end
        end
        data["order"] = order += 1
        File.write(path, YAML.dump(data.compact, line_width: -1).delete_prefix("---\n"))
        count += 1
      end
    end
  end
  puts "#{count} #{kind}"
end
