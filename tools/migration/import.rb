# One-time import into an empty content directory.
require "yaml"
require "date"
require "fileutils"

abort "Move the existing content directory before importing" if File.exist?("content")
def read(path)
  YAML.load_file(path, permitted_classes: [Date])
end

def save(path, data)
  FileUtils.mkdir_p(File.dirname(path))
  text = data.is_a?(String) ? data : YAML.dump(data.compact, line_width: -1).delete_prefix("---\n")
  File.write(path, text.lines.map(&:rstrip).join("\n").rstrip + "\n")
end

languages = %w[en ru].to_h { |lang| [lang, read("_i18n/#{lang}.yml")] }
students = read("_data/students.yml")
people = (students["students"] + students["external"]).to_h do |st|
  [st["id"], {"name"=>st["name"], "education"=>st["track"], "openreview"=>st["openreview"]}.compact]
end
Dir["_people/*.md"].sort.each do |path|
  id = File.basename(path, ".md")
  profile = read(path).compact
  person = people[id] ||= {}
  names = languages.transform_values { |t| t["people"].fetch(id) }
  abort "Resolve conflicting names for #{id}" if person["name"] && person["name"] != names
  person["name"] = names
  role = profile.delete("position")
  profile.delete("title")
  profile.delete("edit")
  person["directory"] = true
  person["affiliations"] = [{"role"=>"founder"}] if role == "hotd"
  person["degrees"] = [{"degree"=>role == "dos" ? "dsc" : "phd"}] if %w[dos phd].include?(role)
  # A directory label alone does not establish current enrollment.
  person["legacy_group"] = role if %w[gs pgs].include?(role) && !person["education"]
  person.merge!(profile) { |key, a, b| key == "openreview" ? (a + b).uniq : b }
end

def markdown(metadata, body)
  header = YAML.dump(metadata, line_width: -1) + "---\n"
  body.strip.empty? ? header : header + "\n" + body
end

people.each do |id, person|
  bios = {}
  languages.each_key do |lang|
    path = "_i18n/#{lang}/_people/#{id}.md"
    bios[lang] = File.read(path) if File.exist?(path)
  end
  body = bios["en"].to_s.strip.empty? ? bios["ru"].to_s : bios["en"]
  save("content/people/#{id}.md", markdown(person, body))
  save("content/people/#{id}.ru.md", bios["ru"]) if !bios["ru"].to_s.strip.empty? && !bios["en"].to_s.strip.empty?
end

terms = read("_data/schedule.yml")["semesters"]
terms.each do |s|
  save("content/schedule/#{s["id"]}.yml", s.except("id", "season", "year"))
end
languages.each_key do |lang|
  save("content/pages/education/#{lang}.md", File.read("_i18n/#{lang}/education.md").split("{% include schedule.html %}").first.rstrip + "\n")
end
Dir["_course/*.md"].sort.each do |path|
  id = File.basename(path, ".md")
  folder = "content/courses/#{id}"
  course = read(path).compact
  course["title"] = languages.transform_values { |t| t["courses"].fetch(id) }
  team = course.delete("lecturers").to_s.split(",").map(&:strip)
  offered = terms.select { |s| s["groups"].any? { |g| g["courses"].any? { |c| c["course_id"] == id } } }
  offered.each { |s| save("#{folder}/offerings/#{s["id"]}.yml", {"lecturers"=>team}) }
  course["lecturers"] = team if offered.empty?
  languages.each_key do |lang|
    body = File.read("_i18n/#{lang}/_course/#{id}.md").gsub("{{ site.baseurl }}", lang == "ru" ? "/ru" : "")
    body = body.gsub("{{ site.data.courses.deep_learning.grades }}", "#grades-sheet")
    parts = body.split(/{% include course_materials.html .*?%}/)
    parts = [""] if parts.empty?
    parts.each_with_index do |part, i|
      suffix = ["", "-homeworks", "-more"][i]
      if lang == "en" && i.zero?
        save("#{folder}/index.md", markdown(course, part.strip))
      else
        save("#{folder}/#{lang}#{suffix}.md", part.strip + "\n")
      end
    end
  end
end
