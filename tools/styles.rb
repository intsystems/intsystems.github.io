require "sassc"

source = File.read("style.scss").delete_prefix("---\n---\n")
css = SassC::Engine.new(source, load_paths: ["_sass"], style: :compressed).render
File.write(".astro/style.css", css.delete_prefix("\uFEFF"))
