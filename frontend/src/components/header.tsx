import elasticTypeMark from 'images/elasticTypeMark.png'

export const Header = () => (
  <div className="flex flex-row justify-between space-x-6 px-8 py-3.5 bg-black w-full">
    <div className="flex flex-row items-center space-x-4 pr-8 border-r border-ink">
      <a href="/" className="bg-white p-1.5 rounded">
        <img width={118} height={40} src={"/ncsea-logo.png"} alt="ncsea-logo" />
      </a>
      <a href="/">
        <img width={118} height={40} src={elasticTypeMark} alt="Logo" />
      </a>
    </div>
  </div>
)
